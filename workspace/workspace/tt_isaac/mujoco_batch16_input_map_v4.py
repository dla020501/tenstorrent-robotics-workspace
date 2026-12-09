"""Derive force-only compiled input ABI from JAX liveness, not positional guesses."""
import ast
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest


def main():
    import site
    site.addsitedir("/opt/venvs/forge/lib/python3.12/site-packages")
    import jax,mujoco
    import tt_jax
    from mujoco import mjx
    from mujoco.mjx._src import forward
    from jax._src.interpreters import partial_eval
    from .jax_mjx_compat import install
    from .jax_linalg import install_tt_lowerings
    from .mjx_parameter_partition import ParameterizedStage
    from .decplm_parameter_core import FIELDS
    folder=DATA/'decplm/parameterized-core/batch16-v1';path=folder/'input-map.json'
    if path.exists():raise FileExistsError('Preserve liveness proof')
    jax.devices("cpu")
    install_tt_lowerings();install();model_c=mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb'));model=mjx.put_model(model_c);template=mjx.make_data(model_c)
    stage=ParameterizedStage('fwd_acceleration',model,template,forward.fwd_acceleration,FIELDS);info=next(s for s in read_json(folder/'contract.json')['stages'] if s['name']=='fwd_acceleration')
    assert stage.info['inputs']==info['inputs']
    source=folder.parent/'fwd_acceleration-inputs-0.npz'
    with np.load(source) as a:values=[a[str(i)].copy() for i in info['source_input_selection']]
    function=lambda *args:[stage.function(*args)[0]];closed=jax.make_jaxpr(function)(*values)
    _,_,live=partial_eval.dce_jaxpr_consts(closed.jaxpr,[True]);selection=[i for i,v in enumerate(live) if v]
    graph=folder/'fwd_acceleration/codegen/graph_0/main.py';tree=ast.parse(graph.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_main')
    indices=sorted({ast.literal_eval(n.slice) for n in ast.walk(fn) if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and n.value.id=='activations'})
    assert indices==list(range(len(selection))) and selection==[0,1,2,3,4,6,7,8]
    assert info['inputs'][5]=={'data_leaf':read_json(DATA/'decplm/runtime/schema.json')['names']['qLD']}
    paths=[Path(__file__),graph,folder/'contract.json',source,ROOT/'tt_isaac/mjx_parameter_partition.py',ROOT/'tt_isaac/jax_linalg.py',ROOT/'tt_isaac/jax_mjx_compat.py']
    write_json(path,dict(passed=True,input_selection=selection,compiled_argument_indices=indices,sources_sha256={str(p):digest(p) for p in paths},checked_at=now()));print('BATCH16_INPUT_MAP',selection)

if __name__=='__main__':main()
