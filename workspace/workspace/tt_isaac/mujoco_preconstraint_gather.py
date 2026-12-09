"""Original constraints over already-selected contacts, without large gathers."""
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now
from .decplm_parameter_world import digest

FIELDS=('dist','pos','frame','includemargin','friction','solref','solreffriction','solimp','geom')
STATIC_FIELDS=FIELDS[3:]


def build():
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import constraint
    from .mujoco_preconstraint import build as original_build
    _,template,live,schema,source,reference=original_build()
    model=mjx.put_model(mujoco.MjModel.from_binary_path(str(DATA/'decplm/scene-mjx.mjb')))
    leaves,tree=jax.tree_util.tree_flatten(template)
    global_live=[i for i in live if i not in [schema['names']['contact.'+name] for name in ('dist','pos','frame')]]
    if global_live!=[schema['names'][name] for name in ('qpos','qvel','subtree_com','cdof')]:raise ValueError('Original complete global constraint inputs required')
    compact=jax.tree_util.tree_map(lambda value:value[:64],template.contact)
    compact=compact.replace(dim=np.full(64,3),efc_address=36+3*np.arange(64))
    def compute(*args):
        inputs=list(leaves)
        for index,value in zip(global_live,args[:4],strict=True):inputs[index]=value
        full=jax.tree_util.tree_unflatten(tree,inputs)
        contact=dict(zip(FIELDS,args[4:-1],strict=True));valid=jp.arange(64)<args[-1]
        contact['dist']=jp.where(valid,contact['dist'],contact['includemargin']+1.)
        contact['geom1']=contact['geom'][:,0];contact['geom2']=contact['geom'][:,1]
        result=constraint.make_constraint(model,full.replace(contact=compact.replace(**contact),ncon=64,nefc=228))
        rows=jp.concatenate((jp.ones(36,dtype=bool),jp.repeat(valid,3)))
        return jp.where(rows[:,None],result.efc_J,0),jp.where(rows,result.efc_D,0),jp.where(rows,result.efc_aref,0)
    return compute,template,global_live,schema,source,reference


def prepare():
    import jax
    from mujoco.mjx._src import constraint
    from .mujoco_preconstraint import select_contacts
    folder=DATA/'decplm/mujoco-adaptive/preconstraint-gather-v1';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'reference.json'
    if path.exists():raise FileExistsError('Preserve selected-input constraint proof')
    function,template,global_live,schema,source,reference=build()
    compiled=jax.jit(function,backend='cpu',compiler_options={'xla_disable_hlo_passes':'constant_folding'})
    np.savez(folder/'metadata.npz',**{name:np.asarray(getattr(template.contact,name)) for name in STATIC_FIELDS})
    paths=[Path(__file__),ROOT/'tt_isaac/mujoco_preconstraint.py',Path(constraint.__file__),source/'reference.json',source/'contract.json',DATA/'decplm/scene-mjx.mjb']
    report=dict(state='running',passed=False,cases=[],global_input_leaves=global_live,contact_fields=list(FIELDS),
        sources_sha256={str(p):digest(p) for p in paths},inputs_sha256={},native_verified=False,connected_physics_verified=False,speedup_verified=False)
    write_json(path,report)
    try:
        for spec in reference['cases']:
            index=spec['case'];input_path=source/f'case-{index}-constraint-inputs.npz';expected_path=source/f'case-{index}-constraint-reference.npz'
            for p in (input_path,expected_path):report['inputs_sha256'][str(p)]=digest(p)
            with np.load(input_path) as a:
                dist=a[str(schema['names']['contact.dist'])]
                selection=select_contacts(dist,np.asarray(template.contact.includemargin))
                if selection is None:raise ValueError('Reference requires original full fallback')
                mapping,count=selection
                values=[a[str(i)].copy() for i in global_live]
                for name in FIELDS:
                    full=a[str(schema['names']['contact.'+name])] if name in FIELDS[:3] else np.asarray(getattr(template.contact,name))
                    values.append(full[mapping].copy())
                values.append(count)
            actual=[np.asarray(v) for v in compiled(*values)]
            rows=np.r_[np.arange(36),36+(3*mapping[:count,None]+np.arange(3)).ravel()]
            errors={}
            with np.load(expected_path) as expected:
                for name,value in zip(('efc_J','efc_D','efc_aref'),actual,strict=True):
                    wanted=np.zeros_like(value);wanted[:len(rows)]=expected[name][rows]
                    np.testing.assert_allclose(value,wanted,rtol=1e-6,atol=1e-5)
                    errors[name]=float(abs(value-wanted).max())
            np.savez_compressed(folder/f'case-{index}-inputs.npz',**{str(i):v for i,v in enumerate(values)},mapping=mapping)
            np.savez_compressed(folder/f'case-{index}-reference.npz',**dict(zip(('efc_J','efc_D','efc_aref'),actual,strict=True)))
            report['cases'].append(dict(case=index,contacts=int(count),passed=True,errors=errors));write_json(path,report)
            print('SELECTED_INPUT_CONSTRAINT_CPU',index,errors,flush=True)
        report.update(state='checked',passed=True,outputs_sha256={p.name:digest(p) for p in folder.glob('*.npz')})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})


if __name__=='__main__':prepare()
