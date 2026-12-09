"""Export/validate mutable complete-scene core stages on one Tenstorrent chip.

Independent numeric gates only: no task integration or randomized-training
credit. Native state outputs feed subsequent stages without host replacements.
"""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import site
import sys

import numpy as np

from .storage import DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_core import FIELDS,STAGES,POLICY,source_hashes


def checked_reference():
    root=DATA/'decplm';directory=root/'parameterized-core'
    reference=read_json(directory/'reference.json',{})
    if not (reference.get('passed') and reference.get('policy')==POLICY
            and reference.get('source_sha256')==source_hashes()
            and len(reference.get('cases',[]))==8
            and [s['name'] for s in reference.get('stages',[])]==list(STAGES)
            and reference.get('model_sha256')==hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest()
            and reference.get('fixtures_sha256')):
        raise ValueError('Mutable complete-scene core needs current independent serial/batched CPU validation')
    for name,digest in reference['fixtures_sha256'].items():
        if Path(name).name!=name or hashlib.sha256((directory/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Validated mutable-core fixture changed: '+name)
    return root,directory,reference


def export(batch_size):
    root,directory,reference=checked_reference()
    assert batch_size==16
    target=directory/'batch16-v1'
    if target.exists():raise FileExistsError('Preserve batch16 export')
    target.mkdir()
    temporary=target/f'tmp-{os.getpid()}';temporary.mkdir(exist_ok=True)
    os.environ.update(TT_VISIBLE_DEVICES='0',JAX_PLATFORMS='tt,cpu',TMPDIR=str(temporary))
    site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
    contract={'state':'exporting','policy':POLICY,'batch_size':batch_size,'task_success':False,
        'reference_sha256':hashlib.sha256((directory/'reference.json').read_bytes()).hexdigest(),
        'native_adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'stages':[]}
    path=target/'contract.json';write_json(path,contract)
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import jax
            import mujoco
            from mujoco import mjx
            from mujoco.mjx._src import smooth,forward
            from tt_jax import codegen_py
            from .jax_linalg import install_tt_lowerings
            from .jax_mjx_compat import install
            from .mjx_parameter_partition import ParameterizedStage
            cpu=jax.devices('cpu')[0];install_tt_lowerings();install()
            model_c=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
            with jax.default_device(cpu):model=mjx.put_model(model_c);template=mjx.make_data(model_c)
            for expected in reference['stages']:
                name=expected['name']
                if name in ('kinematics','fwd_actuation'):
                    contract['stages'].append({**expected,'device_kernel':True});write_json(path,contract);continue
                fn=getattr(smooth,name,None) or getattr(forward,name)
                stage=ParameterizedStage(name,model,template,fn,FIELDS)
                # TT-compatible zero-spring/transmission rewrites can eliminate
                # an unused Data input. Preserve semantic field mapping and
                # validate the rewritten program on every original CPU fixture;
                # never silently admit an added input or changed output layout.
                if any(item not in expected['inputs'] for item in stage.info['inputs']):
                    raise ValueError('Mutable stage requires an unvalidated input: '+name)
                selection=[expected['inputs'].index(item) for item in stage.info['inputs']]
                if stage.info['input_shapes']!=[expected['input_shapes'][i] for i in selection]:
                    raise ValueError('Mutable stage input shape drift: '+name)
                for key in ('output_leaves','output_shapes'):
                    if stage.info[key]!=expected[key]:raise ValueError('Mutable stage layout drift: '+name+' '+key)
                output_leaves=list(stage.outputs);output_shapes=list(stage.info['output_shapes']);function=stage.function
                if name=='fwd_acceleration':
                    assert len(output_leaves)==2
                    original_function=function
                    def force_only(*args,_fn=original_function):return [_fn(*args)[0]]
                    function=force_only;output_leaves=output_leaves[:1];output_shapes=output_shapes[:1]
                records=[];serial_outputs=[]
                cpu_program=jax.jit(function,backend='cpu');rewrite_errors=[]
                for case in range(4):
                    with np.load(directory/f'{name}-inputs-{case}.npz') as a:
                        values=[a[str(i)].copy() for i in selection]
                        records.append(values)
                    actual=cpu_program(*values);serial_outputs.append([np.asarray(v) for v in actual])
                    with np.load(directory/f'{name}-reference-{case}.npz') as oracle:
                        errors=[]
                        for index,value in zip(output_leaves,actual):
                            value=np.asarray(value);np.testing.assert_allclose(value,oracle[str(index)],rtol=1e-4,atol=1e-4,err_msg=name+' compatible CPU rewrite')
                            errors.append(float(np.max(abs(value-oracle[str(index)]))))
                        rewrite_errors.append(max(errors,default=0.))
                ids=[(i*3)%len(records) for i in range(batch_size)]
                inputs=[np.stack(values) for values in zip(*[records[i] for i in ids])]
                function=jax.vmap(function)
                batched=jax.jit(function,backend='cpu')(*inputs)
                for output,value in enumerate(batched):np.testing.assert_allclose(np.asarray(value),np.stack([serial_outputs[i][output] for i in ids]),rtol=1e-5,atol=1e-5)
                assert all(v.shape[0]==16 for v in inputs)
                print('EXPORT_PARAMETER_CORE',name,'batch',batch_size,flush=True)
                codegen_py(function,*[jax.device_put(v,jax.devices('tt')[0]) for v in inputs],
                    compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},
                    export_path=str(target/name/'codegen'))
                graph=target/name/'codegen/graph_0/main.py'
                info={**stage.info,'output_leaves':output_leaves,'output_shapes':output_shapes}
                contract['stages'].append({**info,'source_input_selection':selection,'actual_batch_size':16,'batch_fixture_ids':ids,
                    'compatible_rewrite_cpu_max_errors':rewrite_errors,
                    'graph_sha256':hashlib.sha256(graph.read_bytes()).hexdigest()})
                write_json(path,contract)
            contract['state']='exported'
        except BaseException as error:
            contract.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:write_json(path,{**contract,'updated_at':now()})
    return contract


if __name__=='__main__':export(16)
