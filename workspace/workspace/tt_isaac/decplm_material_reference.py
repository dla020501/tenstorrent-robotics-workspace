"""Full-scene material/bucket/projection reference against original source code."""
import ast
import copy
import __future__
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .storage import DATA,read_json,write_json,now
from .decplm_parameter_world import digest
from . import decplm_materials as materials


def source_hashes():
    directory=DATA/'decplm/materials'
    files=[Path(__file__),Path(__file__).with_name('decplm_materials.py'),Path(__file__).with_name('jax_materials.py'),
        Path(__file__).with_name('physx_material_oracle.py'),materials.BASE,materials.FINETUNE,materials.LOW_LEVEL,
        materials.USD,materials.CUBE,materials.CONVERSION,
        DATA/'decplm/interval-wrenches/upstream-v2.1.1/events.py',
        DATA/'decplm/interval-wrenches/upstream-v2.1.1/sources.json',directory/'upstream-physx-5.4.2/sources.json']
    files.extend(directory/'upstream-physx-5.4.2'/name for name in read_json(directory/'upstream-physx-5.4.2/sources.json'))
    return {str(path):digest(path) for path in files}


def sampler_audit(model):
    try:import torch
    except ModuleNotFoundError:
        import site,sys
        from .storage import ROOT
        site.addsitedir(str(ROOT/f'.venv/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'))
        import torch
    import mujoco
    source=DATA/'decplm/interval-wrenches/upstream-v2.1.1/events.py'
    manifest=read_json(source.parent/'sources.json')
    if digest(source)!=manifest[source.name]['sha256']:raise ValueError('Original Isaac Lab material source changed')
    node=next(copy.deepcopy(n) for n in ast.parse(source.read_text()).body
        if isinstance(n,ast.ClassDef) and n.name=='randomize_rigid_body_material')
    properties,modes,rows=materials.geometry(model)
    class View:
        def __init__(self,agent):
            self.rows=sorted((r for r in rows if r['agent']==agent),key=lambda r:r['geom'])
            self.max_shapes=len(self.rows)
            self.materials=torch.from_numpy(properties[[r['geom'] for r in self.rows]][None].copy())
            self.body_names=[model.body(i).name.split('/')[-1] for i in range(model.nbody) if model.body(i).name.startswith(f'robot{agent}/')]
            self.link_paths=[[f'/robot{agent}/'+name for name in self.body_names]]
        def get_material_properties(self):return self.materials.clone()
        def set_material_properties(self,value,env_ids):self.materials=value.clone()
    class Rigid:pass
    class Articulation(Rigid):
        def __init__(self,agent):
            self.root_physx_view=View(agent)
            def body_view(path):return SimpleNamespace(max_shapes=sum(r['body']==path.rsplit('/',1)[-1] for r in self.root_physx_view.rows))
            self._physics_sim_view=SimpleNamespace(create_rigid_body_view=body_view)
    class Base:
        def __init__(self,cfg,env):pass
    assets={key:Articulation(i) for i,key in enumerate(('robot','robot_1'))}
    class Scene:
        num_envs=1
        def __getitem__(self,key):return assets[key]
    env=SimpleNamespace(scene=Scene())
    namespace={'torch':torch,'ManagerTermBase':Base,'RigidObject':Rigid,'Articulation':Articulation}
    namespace['SceneEntityCfg']=lambda name:SimpleNamespace(name=name)
    namespace['math_utils']=SimpleNamespace(sample_uniform=lambda lo,hi,shape,device:(hi-lo)*torch.rand(shape,device=device)+lo)
    tree=ast.Module(body=[node],type_ignores=[]);ast.fix_missing_locations(tree)
    exec(compile(tree,str(source),'exec',flags=__future__.annotations.compiler_flag),namespace)
    port_rng=np.random.default_rng(531);original_rng=np.random.default_rng(531)
    unit=lambda shape:port_rng.random(shape,dtype=np.float32)
    integers=lambda high,shape:port_rng.integers(0,high,shape)
    port=materials.MaterialBuckets(model,unit_sampler=unit,index_sampler=integers)
    def rand(*shape,device=None,**kwargs):
        if len(shape)==1 and isinstance(shape[0],(list,tuple)):shape=shape[0]
        return torch.from_numpy(original_rng.random(shape,dtype=np.float32))
    def randint(low,high,size,device=None,**kwargs):return torch.from_numpy(original_rng.integers(low,high,size))
    configs=[];terms=[]
    with patch.object(torch,'rand',rand),patch.object(torch,'randint',randint):
        for term in materials.specification():
            view=assets[term['asset']].root_physx_view
            selected=slice(None) if term['body_names']=='.*' else [view.body_names.index(term['body_names'])]
            params={k:term[k] for k in ('static_friction_range','dynamic_friction_range','restitution_range','num_buckets','make_consistent')}
            params['asset_cfg']=SimpleNamespace(name=term['asset'],body_ids=selected)
            cfg=SimpleNamespace(params=params);configs.append(cfg)
            original=namespace['randomize_rigid_body_material'](cfg,env);terms.append(original)
            np.testing.assert_array_equal(original.material_buckets.numpy(),port.buckets[term['name']])
        for original,cfg in zip(terms,configs):original(env,None,**cfg.params)
    for asset in assets.values():
        view=asset.root_physx_view
        np.testing.assert_array_equal(view.materials.numpy()[0],port.properties[[r['geom'] for r in view.rows]])
    return {'passed':True,'terms':len(terms),'buckets_per_term':64,'robot_collision_shapes':70,
        'tables_and_final_shape_properties_exact_on_identical_tape':True,
        'source_sha256':digest(source),'original_physx_shape_ordinal_equivalence':False,
        'scope':'Actual pinned Isaac Lab class init/call on an explicit USD-labeled shape-order facade; not SDK shape-order or whole environment equivalence'}


def reference():
    import os
    os.environ['JAX_PLATFORMS']='cpu'
    import jax
    import mujoco
    from .jax_materials import pair_coefficients,friction_pair,POLICY
    from .physx_material_oracle import build,combine,project
    root=DATA/'decplm';directory=root/'materials';directory.mkdir(exist_ok=True)
    model=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    schema=read_json(root/'runtime/schema.json');names=schema['names']
    compact=read_json(root/'compact/contract.json');groups=[g for g in schema['groups'] if g['id'] in compact['groups']]
    selected=np.concatenate([np.arange(g['contact_start'],g['contact_stop']) for g in groups])
    with np.load(root/'runtime/initial.npz') as a:pairs=a[str(names['contact.geom'])].copy().astype('int32')
    report={'state':'checking','passed':False,'policy':POLICY,'cases':[], 'projection_cases':[],
        'model_sha256':digest(root/'scene-mjx.mjb'),'source_sha256':source_hashes(),
        'contact_layout_sha256':digest(root/'runtime/schema.json'),'compact_layout_sha256':digest(root/'compact/contract.json'),
        'initial_layout_sha256':digest(root/'runtime/initial.npz'),
        'projection_scale_source_sha256':digest(root/'interval-wrenches/connected/step-0.npz'),
        'pair_count':len(pairs),'compact_pair_count':len(selected),'task_success':False,
        'native_execution_verified':False,'original_domain_randomization_verified':False,
        'scope':'Full original collision-shape material sampling and all contact pair coefficients; pinned source projection equations only, not a complete dual-friction/TGS/runtime port'}
    path=directory/'reference.json';write_json(path,report)
    try:
        report['sampler']=sampler_audit(model)
        oracle,report['cpp_oracle']=build(directory)
        mapping,modes,rows=materials.geometry(model);report['geometry_mapping']=rows
        report['material_terms']=materials.specification()
        fn=jax.jit(lambda p,m:pair_coefficients(p,m,pairs))
        project_fn=jax.jit(friction_pair)
        for case in range(5):
            if case==0:
                properties=mapping.copy();case_modes=modes.copy()
                for row in rows:properties[row['geom']]=[50.,50.,0.] if row['body']=='ContactPad' else [.5,.5,0.]
            else:
                sample=materials.MaterialBuckets(model,seed=case+40);properties=sample.properties;case_modes=sample.modes
                write_json(directory/f'material-sample-{case}.json',sample.snapshot())
                if case==4:
                    rng=np.random.default_rng(18)
                    case_modes=rng.integers(0,4,(model.ngeom,2),dtype='int32')
                    properties=properties.copy();properties[:,2]=rng.uniform(0.,1.,model.ngeom)
                    for column in range(2):
                        observed=np.unique(np.column_stack((case_modes[pairs[:,0],column],case_modes[pairs[:,1],column])),axis=0)
                        if len(observed)!=16:raise AssertionError('Mixed combine-mode fixture misses a priority pairing')
            expected=combine(oracle,properties,case_modes,pairs);actual=np.asarray(fn(properties,case_modes.astype('float32')))
            np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-6)
            if np.any(actual[:,0]<actual[:,1]):raise AssertionError('Combined static friction is below combined dynamic friction')
            file=f'pairs-{case}.npz'
            np.savez(directory/file,properties=properties,modes=case_modes.astype('float32'),pairs=pairs,selected=selected,
                full_reference=expected,compact_reference=expected[selected])
            item={'case':case,'file':file,'passed':True,'source_profile_case':case<4,
                'max_cpp_error':float(abs(actual-expected).max()),'maximum_combined_friction':float(actual[:,:2].max())}
            report['cases'].append(item);write_json(path,report);print('CPU_FULL_SCENE_MATERIALS',item,flush=True)
        # Same vector width as the full current compact scene. Real recorded
        # impulses provide scale; explicit boundary fixtures test stick/slip.
        with np.load(root/'interval-wrenches/connected/step-0.npz') as a:
            force=a['line.1'][compact['limit_rows']:].reshape(-1,3).copy()
        if len(force)!=len(selected):raise ValueError('Recorded contact impulse layout changed')
        rng=np.random.default_rng(37);normal=np.maximum(force[:,0],0.)*.005
        static=rng.uniform(.3,50,len(selected)).astype('float32');dynamic=static*rng.uniform(.2,1,len(selected)).astype('float32')
        scale=np.full(len(selected),.5,dtype='float32');previous=force[:,1:]*.005
        potential=previous+rng.uniform(-1,1,previous.shape).astype('float32')*normal[:,None]*static[:,None]
        # Exact 3-4-5 norm at the static boundary; just above it switches to
        # dynamic friction. Zero normal/impulse remains finite and zero.
        potential[:4]=[[3,4],[6,8],[0,0],[3,4]];normal[:4]=[1,1,0,0]
        static[:4]=5;dynamic[:4]=3;scale[:4]=1;previous[:4]=0
        expected=project(oracle,potential,normal,static,dynamic,scale,previous)
        actual=[np.asarray(v) for v in project_fn(potential,normal,static,dynamic,scale,previous)]
        for got,want in zip(actual,expected):np.testing.assert_allclose(got,want,rtol=1e-6,atol=1e-6)
        np.testing.assert_array_equal(actual[1],expected[1])
        file='friction-projection.npz';np.savez(directory/file,**{str(i):v for i,v in enumerate((potential,normal,static,dynamic,scale,previous))},
            **{'output.'+str(i):v for i,v in enumerate(expected)})
        report['projection_cases']=[{'file':file,'pairs':len(selected),'passed':True,
            'sticking_pairs':int(np.count_nonzero(expected[1]==0)),'sliding_pairs':int(np.count_nonzero(expected[1]))}]
        np.savez(directory/'pair-layout.npz',pairs=pairs,selected=selected)
        report.update(state='checked',passed=True,fixtures_sha256={p.name:digest(p) for p in directory.glob('*.npz')})
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':reference()
