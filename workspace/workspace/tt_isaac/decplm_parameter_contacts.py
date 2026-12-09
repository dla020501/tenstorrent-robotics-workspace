"""Mutable inertial weights in the original fixed-layout contact constraints.

Uses recorded native contact points and independent C kinematics/Jacobians.
Numeric fixtures never replace or feed a running physical task.
"""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_core import case_models

POLICY='decplm-parameterized-contact-weights-v1'
FIELDS=('body_invweight0','dof_invweight0')


def source_hashes():
    files=('decplm_parameter_contacts.py','decplm_parameter_core.py','mjx_parameter_partition.py',
           'decplm_compact.py','decplm_broadphase.py')
    return {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}


def kbi(model,solref,solimp,position):
    import mujoco
    timeconst,ratio=map(float,solref)
    if not (int(model.opt.disableflags)&int(mujoco.mjtDisableBit.mjDSBL_REFSAFE)):
        timeconst=max(timeconst,2*model.opt.timestep)
    minimum,maximum,width,mid,power=map(float,solimp)
    minimum=float(np.clip(minimum,mujoco.mjMINIMP,mujoco.mjMAXIMP));maximum=float(np.clip(maximum,mujoco.mjMINIMP,mujoco.mjMAXIMP))
    x=abs(position)/max(width,mujoco.mjMINVAL)
    if x>=1:impedance=maximum
    else:
        y=x**power/mid**(power-1) if x<mid else 1-(1-x)**power/(1-mid)**(power-1)
        impedance=float(np.clip(minimum+y*(maximum-minimum),minimum,maximum))
    stiffness=1/(maximum**2*timeconst**2*ratio**2) if solref[0]>0 else -solref[0]/maximum**2
    damping=2/(maximum*timeconst) if solref[1]>0 else -solref[1]/maximum
    return stiffness,damping,impedance


def independent_rows(model,data,contact,nl):
    """C point Jacobians and scalar impedance for every original constraint row."""
    import mujoco
    ncon=len(contact['dist']);jac=np.zeros((nl+3*ncon,model.nv));weight=np.zeros(nl+3*ncon);target=weight.copy()
    hinges=np.flatnonzero(np.isin(model.jnt_type,[2,3])&model.jnt_limited)
    if len(hinges)!=nl:raise ValueError('Add independent reference for changed non-hinge joint constraint types')
    for row,joint in enumerate(hinges):
        value=data.qpos[model.jnt_qposadr[joint]];lo,hi=model.jnt_range[joint]
        dist_min,dist_max=value-lo,hi-value
        position=float(min(dist_min,dist_max)-model.jnt_margin[joint]);active=position<0
        dof=model.jnt_dofadr[joint]
        if active:jac[row,dof]=1. if dist_min<dist_max else -1.
        stiffness,damping,impedance=kbi(model,model.jnt_solref[joint],model.jnt_solimp[joint],position)
        weight[row]=1/max(model.dof_invweight0[dof]*(1-impedance)/impedance,mujoco.mjMINVAL)
        target[row]=-damping*(jac[row]@data.qvel)-stiffness*impedance*(position if active else 0.)
    for ci in range(ncon):
        first,second=model.geom_bodyid[contact['geom'][ci]]
        position=float(contact['dist'][ci]-contact['includemargin'][ci]);active=position<0
        rows=slice(nl+3*ci,nl+3*ci+3)
        if active:
            one=np.zeros((3,model.nv));two=one.copy();point=contact['pos'][ci].astype('float64')
            mujoco.mj_jac(model,data,one,None,point,int(first));mujoco.mj_jac(model,data,two,None,point,int(second))
            jac[rows]=contact['frame'][ci].astype('float64')@(two-one)
        inverse=float(model.body_invweight0[first,0]+model.body_invweight0[second,0]);mu=contact['friction'][ci]
        inverses=[inverse,inverse/model.opt.impratio,inverse/model.opt.impratio*(mu[0]/mu[1])**2]
        refs=contact['solreffriction'][ci] if np.any(contact['solreffriction'][ci]) else contact['solref'][ci]
        for axis,ref in enumerate((contact['solref'][ci],refs,refs)):
            stiffness,damping,impedance=kbi(model,ref,contact['solimp'][ci],position)
            address=nl+3*ci+axis
            weight[address]=1/max(inverses[axis]*(1-impedance)/impedance,mujoco.mjMINVAL)
            target[address]=-damping*(jac[address]@data.qvel)-stiffness*impedance*(position if active and axis==0 else 0.)
    return jac,weight,target


def kernel(model,full,groups):
    import jax
    import jax.numpy as jp
    from mujoco.mjx._src import constraint
    from .decplm_compact import subset_state
    from .mjx_parameter_partition import ParameterizedStage
    schema=read_json(DATA/'decplm/runtime/schema.json');names=schema['names']
    compact,selected,_=subset_state(full,groups)
    stage=ParameterizedStage('constraints',model,compact,constraint.make_constraint,FIELDS)
    compact_leaves,_=jax.tree_util.tree_flatten(compact)
    dynamic={names['contact.'+name] for name in ('dist','pos','frame','friction')}
    material={index for name,index in names.items() if name.startswith('contact.') and index not in dynamic}
    constants={i:compact_leaves[entry['data_leaf']] for i,entry in enumerate(stage.info['inputs'])
        if 'data_leaf' in entry and (entry['data_leaf'] in material or entry['data_leaf']==names['efc_type'])}
    live=[i for i in range(len(stage.inputs)) if i not in constants]
    output_names=('efc_J','efc_D','efc_aref');outputs=[stage.outputs.index(names[name]) for name in output_names]
    def function(*values):
        arguments=dict(zip(live,values));arguments.update(constants)
        for index,entry in enumerate(stage.info['inputs']):
            if entry.get('data_leaf') in dynamic:
                value=arguments[index]
                arguments[index]=jp.concatenate([value[g['contact_start']:g['contact_stop']] for g in groups])
        result=stage.function(*[arguments[i] for i in range(len(stage.inputs))])
        return tuple(result[i] for i in outputs)
    info={'inputs':[stage.info['inputs'][i] for i in live],'output_names':output_names,
        'contact_slots':len(selected),'constraint_rows':int(compact.nefc),'limit_rows':int(compact.nl),
        'groups':[g['id'] for g in groups]}
    return function,info,selected


def reference():
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import constraint
    from .decplm_broadphase import metadata
    from .decplm_compact import subset_state
    root=DATA/'decplm';directory=root/'parameterized-contacts';directory.mkdir(exist_ok=True)
    model_path=root/'scene-mjx.mjb';base=mujoco.MjModel.from_binary_path(str(model_path))
    models,selection=case_models(base);jax_models=[mjx.put_model(m) for m in models]
    report={'state':'checking','passed':False,'policy':POLICY,'task_success':False,
        'source_sha256':source_hashes(),'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'compact_contract_sha256':hashlib.sha256((root/'compact/contract.json').read_bytes()).hexdigest(),
        'input_configuration_sha256':{name:hashlib.sha256((root/name).read_bytes()).hexdigest()
            for name in ('compact/contract.json','runtime/schema.json')},
        'recorded_geometry_sources':{},
        'npu_contact_parameter_execution_verified':False,'original_domain_randomization_verified':False,
        'selection':selection,'cases':[],'scope':'Mutable body/DoF inverse-mass contact weighting on actual recorded native points; all original joint rows and supported contact slots checked against independent C point Jacobians/scalar impedance. No contact solve/integration, randomized task or PhysX equivalence credit'}
    path=directory/'reference.json';write_json(path,report);program=None
    try:
        for original_case in range(4):
            source=root/f'failure-probe/policy-8582c1620d3643aa/step-{original_case}.npz'
            report['recorded_geometry_sources'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
            with np.load(source) as a:saved={key:a[key].copy() for key in a.files}
            for property_case,(m,model) in enumerate(zip(models,jax_models)):
                data=mujoco.MjData(m);data.qpos[:]=saved['before.qpos'];data.qvel[:]=saved['before.qvel'];data.ctrl[:]=saved['ctrl']
                mujoco.mj_forward(m,data)
                full=mjx.put_data(m,data)
                contact,all_groups,_=metadata(model,mjx.make_data(m))
                contact=contact.replace(**{name:jp.asarray(saved['contact.'+name]) for name in ('dist','pos','frame')})
                full=full.replace(contact=contact)
                identifiers=read_json(root/'compact/contract.json')['groups'];groups=[g for g in all_groups if g['id'] in identifiers]
                if program is None:
                    function,info,selected=kernel(model,full,groups);program=jax.jit(function,backend='cpu');report.update(contract=info)
                values={name:getattr(model,name) for name in FIELDS};leaves,_=jax.tree_util.tree_flatten(full)
                arguments=[values[entry['parameter']] if 'parameter' in entry else leaves[entry['data_leaf']] for entry in info['inputs']]
                actual=[np.asarray(v) for v in program(*arguments)]
                compact,_,_=subset_state(full,groups)
                expected=jax.jit(lambda state:constraint.make_constraint(model,state),backend='cpu')(compact)
                for name,value in zip(info['output_names'],actual):
                    np.testing.assert_allclose(value,np.asarray(getattr(expected,name)),rtol=1e-5,atol=1e-4,err_msg=name+' direct mutable model')
                contact_fields={name:np.asarray(getattr(contact,name))[selected] for name in
                    ('dist','pos','frame','geom','includemargin','friction','solref','solreffriction','solimp')}
                independent=independent_rows(m,data,contact_fields,int(compact.nl))
                errors=[]
                for name,value,oracle in zip(info['output_names'],actual,independent):
                    np.testing.assert_allclose(value,oracle,rtol=1e-4,atol=1e-3 if name=='efc_aref' else 1e-4,err_msg=name+' independent C')
                    errors.append(float(np.max(abs(value-oracle))))
                if property_case==0:nominal=actual[1].copy()
                effect=float(np.linalg.norm(actual[1]-nominal))
                if property_case and effect<=1e-3:raise AssertionError('New inertial parameters did not affect contact/joint weighting')
                key=f'case-{original_case}-{property_case}'
                np.savez(directory/(key+'-inputs.npz'),**{str(i):np.asarray(v) for i,v in enumerate(arguments)})
                np.savez(directory/(key+'-reference.npz'),**{str(i):v for i,v in enumerate(actual)})
                entry={'original_case':original_case,'property_case':property_case,'prefix':key,
                    'active_contacts':int(np.count_nonzero(contact_fields['dist']-contact_fields['includemargin']<0)),
                    'independent_errors':dict(zip(info['output_names'],errors)),'weight_effect_norm':effect,'passed':True}
                report['cases'].append(entry);write_json(path,report);print('PARAMETERIZED_CONTACT_CPU',entry,flush=True)
        report['fixtures_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob('*.npz')
                                   if not p.name.endswith('-native.npz')}
        report.update(state='checked',passed=True)
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference']);parser.parse_args()
    result=reference();raise SystemExit(0 if result['passed'] else 1)
