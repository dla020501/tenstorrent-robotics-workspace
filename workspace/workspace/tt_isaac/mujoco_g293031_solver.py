"""Expanded C contacts and complete g29 mesh slots through the original constraint/Newton law.

Separate reference/export/native artifacts preserve all preceding graphs and
failed episode evidence. This module does not grant full-trajectory acceptance.
"""
import argparse
import os
from pathlib import Path

import numpy as np

from .storage import DATA,ROOT,read_json,write_json,now
from .decplm_parameter_world import digest


def directory():return DATA/'decplm/mujoco-adaptive/g293031-solver-v1'


def sources():
    from mujoco.mjx._src import constraint
    from . import jax_newton,mjx_partition,mujoco_cbox_layout,decplm_compact,mujoco_ground_variant
    from .mujoco_cbox_scene import directory as scene_directory
    files=[Path(__file__),Path(constraint.__file__),Path(jax_newton.__file__),Path(mjx_partition.__file__),
        Path(mujoco_cbox_layout.__file__),Path(decplm_compact.__file__),Path(mujoco_ground_variant.__file__),
        scene_directory()/'contract.json',scene_directory()/'native.json',scene_directory()/'audit.json']
    from .mujoco_g29 import directory as g29_directory
    files += [ROOT/'tt_isaac/mujoco_g29.py',g29_directory()/'reference.json']
    for group in ('g30','g31'):files += [ROOT/('tt_isaac/mujoco_'+group+'.py'),DATA/('decplm/mujoco-adaptive/'+group+'-v1/reference.json')]
    return {str(p):digest(p) for p in files}


def prepare():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import constraint
    from .mujoco_cbox_scene import checked,directory as scene_directory
    from .mujoco_cbox_layout import expand_state
    from .decplm_compact import subset_state
    from .decplm_broadphase import metadata
    from .mujoco_ground_variant import place_c_contacts
    from .mjx_partition import DataStage
    from .jax_newton import iteration
    checked();scene=scene_directory();audit=read_json(scene/'audit.json',{})
    if not audit.get('passed') or audit.get('native_sha256')!=digest(scene/'native.json') or len(audit.get('cases',[]))!=22:
        raise ValueError('Require actual geometry-to-all50-contact native/C audit')
    folder=directory();folder.mkdir(parents=True,exist_ok=True)
    if (folder/'reference.json').exists():raise FileExistsError('Preserve expanded solver reference')
    root=DATA/'decplm';schema=read_json(root/'runtime/schema.json')
    model_c=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'));model=mjx.put_model(model_c)
    old_contract=read_json(root/'compact/contract.json');identifiers=sorted(old_contract['groups']+['g29','g30','g31'],key=lambda x:int(x[1:]))
    fixtures=[];c_data=[];sources_recorded={};cases=[]
    for case,step in enumerate((462,476,1200)):
        path=root/'rollouts/mujoco-policy-ground-01/physics'/f'step-{step:05d}.npz';sources_recorded[str(path)]=digest(path)
        with np.load(path) as a:record={k:a[k].copy() for k in a.files}
        d=mujoco.MjData(model_c)
        for name in ('qpos','qvel'):getattr(d,name)[:]=record['before_'+name]
        d.ctrl[:]=record['after_ctrl'];mujoco.mj_forward(model_c,d)
        raw=mjx.put_data(model_c,d);contact,groups,_=metadata(model,raw)
        template,expanded_schema,old_to_new=expand_state(raw.replace(contact=contact),schema)
        full,_=place_c_contacts(template,template,d,expanded_schema['groups'])
        if (full.ncon,full.nefc)!=(12495,37521) or full.efc_J.shape!=(37521,54):
            raise ValueError('Every full-state extent must preserve the expanded observer rows')
        # Exact native-produced FP32 C manifold is consumed, rather than any
        # CPU-generated replacement for the old SAT g14 outputs.
        scene_case=next(c for c in read_json(scene/'contract.json')['cases'] if c.get('step')==step and c['kind']=='recorded-native-geometry')
        native_file=scene/f"actual-{scene_case['case']}.npz";sources_recorded[str(native_file)]=digest(native_file)
        g14=next(g for g in expanded_schema['groups'] if g['id']=='g14');begin,end=g14['contact_start'],g14['contact_stop']
        with np.load(native_file) as a:
            full=full.replace(contact=full.contact.replace(**{name:getattr(full.contact,name).at[begin:end].set(jp.asarray(a[name]))
                for name in ('dist','pos','frame')}))
        selected=[g for g in expanded_schema['groups'] if g['id'] in identifiers]
        compact,indices,rows=subset_state(full,selected)
        fixtures.append((full,compact,indices,rows));c_data.append(d)
        cases.append(dict(case=case,step=step,kind='original-recorded-state',c_contacts=int(d.ncon)))
    # Supplemental loaded144-slot stress case. Geometry points are a static
    # collision fixture, not a replay or original-task state.
    from .mujoco_g29 import directory as g29_directory,checked_reference
    checked_reference();full=fixtures[0][0]
    g29=next(g for g in expanded_schema['groups'] if g['id']=='g29')
    begin,end=g29['contact_start'],g29['contact_stop']
    witness=g29_directory()/'reference-10.npz';sources_recorded[str(witness)]=digest(witness)
    updates=dict(dist=jp.ones(full.ncon),pos=jp.zeros((full.ncon,3)),frame=jp.broadcast_to(jp.eye(3),(full.ncon,3,3)))
    with np.load(witness) as a:
        for i,name in enumerate(('dist','pos','frame')):updates[name]=updates[name].at[begin:end].set(jp.asarray(a[str(i)]))
    loaded=full.replace(contact=full.contact.replace(**updates));loaded_compact,loaded_indices,loaded_rows=subset_state(loaded,selected)
    fixtures.append((loaded,loaded_compact,loaded_indices,loaded_rows));c_data.append(None)
    cases.append(dict(case=3,step=None,kind='static-loaded-g29-constraint-witness',c_contacts=None))
    for group in ('g30','g31'):
        full=fixtures[0][0];g=next(g for g in expanded_schema['groups'] if g['id']==group)
        start,stop=g['contact_start'],g['contact_stop']
        witness=DATA/('decplm/mujoco-adaptive/'+group+'-v1/reference-10.npz');sources_recorded[str(witness)]=digest(witness)
        updates=dict(dist=jp.ones(full.ncon),pos=jp.zeros((full.ncon,3)),frame=jp.broadcast_to(jp.eye(3),(full.ncon,3,3)))
        with np.load(witness) as a:
            for i,name in enumerate(('dist','pos','frame')):updates[name]=updates[name].at[start:stop].set(jp.asarray(a[str(i)]))
        loaded=full.replace(contact=full.contact.replace(**updates));loaded_compact,loaded_indices,loaded_rows=subset_state(loaded,selected)
        fixtures.append((loaded,loaded_compact,loaded_indices,loaded_rows));c_data.append(None)
        cases.append(dict(case=len(cases),step=None,kind='static-loaded-'+group+'-constraint-witness',c_contacts=None))
    full,compact,indices,rows=fixtures[0]
    stage=DataStage('cbox-expanded-constraints',model,compact,constraint.make_constraint)
    leaves,_=jax.tree_util.tree_flatten(compact);names=schema['names']
    dynamic={names[n] for n in ('contact.dist','contact.pos','contact.frame')}
    contact_indices={v for n,v in names.items() if n.startswith('contact.')}
    constants={i:leaves[i] for i in stage.inputs if i in contact_indices-dynamic or i==names['efc_type']}
    live=[i for i in stage.inputs if i not in constants]
    output_fields=('efc_J','efc_D','efc_aref');positions=[stage.outputs.index(names[n]) for n in output_fields]
    def constraints_program(*values):
        arguments=dict(zip(live,values));arguments.update(constants)
        for i in dynamic:
            if i in arguments:arguments[i]=jp.concatenate([arguments[i][g['contact_start']:g['contact_stop']] for g in selected])
        result=stage.function(*[arguments[i] for i in stage.inputs])
        return tuple(result[i] for i in positions)
    def newton_program(a,mass,smooth,free,friction,jac,weight,target):
        state=compact.replace(qM=mass,qfrc_smooth=smooth,qacc_smooth=free,contact=compact.contact.replace(friction=friction),
            efc_J=jac,efc_D=weight,efc_aref=target)
        return iteration(model,state,a)
    def expand_program(force):
        pieces=[force[:compact.nl]];cursor=0;offset=compact.nl
        for group in selected:
            start,stop=group['contact_start'],group['contact_stop']
            if start>cursor:pieces.append(jp.zeros((start-cursor)*3,dtype=force.dtype))
            size=(stop-start)*3;pieces.append(force[offset:offset+size]);offset+=size;cursor=stop
        if cursor<full.ncon:pieces.append(jp.zeros((full.ncon-cursor)*3,dtype=force.dtype))
        return (jp.concatenate(pieces),)
    make=jax.jit(constraints_program,backend='cpu');newton=jax.jit(newton_program,backend='cpu')
    full_make=jax.jit(lambda d:constraint.make_constraint(model,d),backend='cpu')
    contract=dict(groups=identifiers,contact_slots=int(compact.ncon),constraint_rows=int(compact.nefc),
        full_contact_slots=int(full.ncon),full_constraint_rows=int(full.nefc),limit_rows=int(compact.nl),capacity=50,
        input_leaves=live,outputs=list(output_fields),model_sha256=digest(root/'scene-mjx.mjb'),
        all_original_joint_rows_preserved=True,full_physics_integration_verified=False,task_success=False,checked_at=now())
    write_json(folder/'contract.json',contract);report=dict(**contract,passed=False,cases=[],sources_sha256=sources(),
        recorded_sources_sha256=sources_recorded,scope='Expanded original-scene constraint/Newton CPU proof with actual device C box contact arrays; no corrected trajectory yet')
    try:
        for case,(full_state,compact_state,indices,rows) in zip(cases,fixtures):
            full_leaves,_=jax.tree_util.tree_flatten(full_state);inputs=[full_leaves[i] for i in live]
            result=make(*inputs);expected=full_make(full_state);errors={}
            omitted=np.setdiff1d(np.arange(full.nefc),rows)
            for name,value in zip(output_fields,result):
                errors[name]=float(abs(value-getattr(expected,name)[rows]).max())
                np.testing.assert_allclose(value,getattr(expected,name)[rows],rtol=1e-6,atol=1e-5)
                if name in ('efc_J','efc_aref') and np.any(np.asarray(getattr(expected,name)[omitted])):
                    raise ValueError('Expanded compact selection omitted active physical rows')
            values=[compact_state.qacc_smooth,compact_state.qM,compact_state.qfrc_smooth,compact_state.qacc_smooth,
                compact_state.contact.friction,*result]
            prefix=f"case-{case['case']}"
            np.savez(folder/(prefix+'-constraint-inputs.npz'),**{str(i):np.asarray(x) for i,x in zip(live,inputs)})
            np.savez(folder/(prefix+'-constraint-reference.npz'),**{name:np.asarray(x) for name,x in zip(output_fields,result)})
            np.savez(folder/(prefix+'-newton-inputs.npz'),**{str(i):np.asarray(x) for i,x in enumerate(values)})
            for count in range(50):
                out=newton(*values);values[0]=out[0]
                if int(out[3]):break
            if not int(out[3]):raise ValueError('Expanded C contact Newton did not converge')
            np.savez(folder/(prefix+'-newton-reference.npz'),**{str(i):np.asarray(x) for i,x in enumerate(out)})
            d=c_data[case['case']];qacc_error=float(abs(np.asarray(out[0])-d.qacc).max()) if d is not None else None
            # Existing trajectory acceptance bounds, translated to one-step
            # velocity: qacc error * .005 must be below original1e-3 bound.
            if qacc_error is not None and qacc_error*model_c.opt.timestep>=1e-3:
                raise ValueError('Corrected CPU candidate exceeds original one-step velocity budget')
            if case['kind'].startswith('static-loaded-'):
                stress=next(g for g in expanded_schema['groups'] if g['id']==case['kind'].split('-')[2])
                g29_rows=np.flatnonzero(np.isin(indices,np.arange(stress['contact_start'],stress['contact_stop'])))
                addresses=compact.nl+(g29_rows[:,None]*3+np.arange(3)).ravel()
                if not np.any(np.asarray(result[0])[addresses]) or not np.any(np.asarray(result[2])[addresses]):
                    raise ValueError('Loaded g29 Jacobian/targets were dropped')
            row=dict(**case,passed=True,iterations=count+1,constraint_errors=errors,max_c_qacc_error=qacc_error,
                omitted_jacobian_and_target_exactly_zero=True)
            report['cases'].append(row);print('CBOX_SOLVER_CPU',row,flush=True)
        # Every expanded solver force row, including new slots5..50, must reach
        # the expanded full observer buffer at its exact new address.
        sentinel=jp.arange(compact.nefc,dtype=jp.float32)+1
        expanded=np.asarray(jax.jit(expand_program,backend='cpu')(sentinel)[0])
        expected=np.zeros(full.nefc,dtype='float32');expected[rows]=np.asarray(sentinel)
        np.testing.assert_array_equal(expanded,expected)
        np.savez(folder/'force-expansion.npz',input=np.asarray(sentinel),expected=expected,actual=expanded)
        np.savez(folder/'metadata.npz',friction=np.asarray(compact.contact.friction),indices=indices,rows=rows)
        report.update(passed=True,all_rows_force_expansion_exact=True,
            fixtures_sha256={p.name:digest(p) for p in folder.iterdir() if p.suffix=='.npz'})
    finally:write_json(folder/'reference.json',{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare']);args=parser.parse_args();prepare()
