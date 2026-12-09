"""Expose real MJX convex intermediates to locate the first native disagreement."""
import argparse
import ast
import fcntl
import inspect
import os
import site
import sys
import textwrap
import numpy as np
from .storage import DATA,write_json,read_json,device_lock_path,now


def prefix_function(module,name,stop_before,outputs):
    function=getattr(module,name)
    if getattr(function,'_tt_source_tree',None) is not None:
        import copy
        tree=copy.deepcopy(function._tt_source_tree)
    elif getattr(function,'_tt_edge_expansion',False):
        # inspect.getsource reads the original MJX file even for its AST-rewritten
        # function. Capture the exact existing expansion transform instead of
        # accidentally reintroducing its enormous dense Cartesian gather masks.
        import copy
        from unittest.mock import patch
        from .jax_mjx_compat import install_edge_pair_expansion
        captured=[];increment=ast.increment_lineno
        def capture(tree,offset):
            captured.append(copy.deepcopy(tree));return increment(tree,offset)
        try:
            module._sat_gaussmap=function._tt_original
            with patch.object(ast,'increment_lineno',capture):install_edge_pair_expansion()
        finally:module._sat_gaussmap=function
        if len(captured)!=1:raise RuntimeError('Cannot capture the actual native SAT rewrite')
        tree=captured[0]
    else:tree=ast.parse(textwrap.dedent(inspect.getsource(function)))
    fn=tree.body[0];fn.decorator_list=[];fn.name='_diagnostic_'+name
    kept=[]
    for node in fn.body:
        if isinstance(node,ast.Assign) and any(isinstance(part,ast.Name) and part.id==stop_before
                                              for target in node.targets for part in ast.walk(target)):break
        if isinstance(node,ast.Return):break
        kept.append(node)
    fn.body=kept+[ast.Return(ast.Tuple([ast.parse(name,mode='eval').body for name in outputs],ctx=ast.Load()))]
    ast.fix_missing_locations(tree);namespace=dict(module.__dict__);exec(compile(tree,'<convex-diagnostic>','exec'),namespace)
    return namespace[fn.name]


def setup(group,stage,platform,pair_limit=None):
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import collision_convex as cc,collision_driver as driver,mesh,math
    from mujoco.mjx._src.collision_types import GeomInfo,ConvexInfo
    cpu=jax.devices('cpu')[0];root=DATA/'decplm';m=mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    from .convex_geometry import rebuild_convex_geometry
    with jax.default_device(cpu):model,_=rebuild_convex_geometry(mjx.put_model(m))
    key,pairs=list(driver._geom_groups(model).items())[int(group[1:])];geom=np.asarray(pairs,dtype='int32')[:,:2]
    if pair_limit is not None:geom=geom[:pair_limit]
    face_names=('best_idx','best_axis','face_a_idx','face_b_idx','ref_face','incident_face','ref_face_norm','incident_face_norm','support')
    face=prefix_function(cc,'_sat_gaussmap','dist',face_names)
    # The first dist assignment is inside get_support, not a top-level node.
    manifold_names=('poly_incident','mask','poly_ref','best','contact_pts','penetration_dir','penetration','dist','pos','normal')
    manifold=prefix_function(cc,'_create_contact_manifold',None,manifold_names)
    edge_names=('edge_a_dir','edge_b_dir','edge_axes','edge_dist','best_edge_idx','best_edge_dist','is_edge_contact','is_minkowski_face','degenerate_edge_axes','dist','pos','normal')
    edge=prefix_function(cc,'_sat_gaussmap',None,edge_names)
    selected_names=('best_edge_idx','best_edge_dist','is_edge_contact','edge_a_pt[best_edge_idx]',
        'edge_a_pt_2[best_edge_idx]','edge_b_pt[best_edge_idx]','edge_b_pt_2[best_edge_idx]',
        'a_closest','b_closest','dist','pos','normal')
    selected=prefix_function(cc,'_sat_gaussmap',None,selected_names)
    def function(position,rotation):
        g1,g2=geom.T
        infos=[GeomInfo(position[g1],rotation[g1],model.geom_size[g1]),GeomInfo(position[g2],rotation[g2],model.geom_size[g2])]
        axes=[0,0]
        for i in (0,1):
            if int(key.types[i])==6:
                infos[i]=mesh.box(infos[i]);axes[i]=jax.tree_util.tree_map(lambda x:None,infos[i]).replace(pos=0,mat=0,size=0,face=0,vert=0)
            elif int(key.types[i])==7:
                infos[i]=ConvexInfo(**vars(infos[i]),**vars(model.mesh_convex[key.data_ids[i]]))
                axes[i]=jax.tree_util.tree_map(lambda x:None,infos[i]).replace(pos=0,mat=0,size=0)
            else:raise ValueError('Probe requires convex inputs')
        def unbatched(c1,c2):
            captured={};original=cc._sat_gaussmap
            def capture(*values):
                if stage=='prefix':result=values
                elif stage=='face':result=face(*values)
                elif stage=='manifold':
                    selection=face(*values)
                    result=manifold(selection[4],selection[5],selection[6],selection[7],-selection[1])
                elif stage=='projection':
                    selection=face(*values)
                    ref,incident,ref_norm,incident_norm=selection[4:8]
                    poly,_=cc._clip(ref,incident,ref_norm,incident_norm)
                    normalized,length=math.normalize_with_norm(ref_norm)
                    distance=(poly-ref[0])@normalized
                    result=(ref_norm,(ref_norm*ref_norm).sum(),length,normalized,distance,
                            poly-distance[:,None]*normalized)
                elif stage=='selected':result=selected(*values)
                else:result=edge(*values)
                captured['result']=result
                return jp.zeros(4),jp.zeros((4,3)),jp.zeros((4,3))
            cc._sat_gaussmap=capture
            try:cc._convex_convex(c1,c2)
            finally:cc._sat_gaussmap=original
            return captured['result']
        return jax.vmap(unbatched,in_axes=axes)(*infos)
    labels={'prefix':('centroid','faces_a','faces_b','vertices_a','vertices_b','normals_a','normals_b','edges_a','edges_b','edge_normals_a','edge_normals_b'),
            'face':face_names,'manifold':manifold_names,'edge':edge_names,
            'projection':('raw_normal','squared_norm','norm','normalized','distance','projected'),'selected':selected_names}[stage]
    return function,labels


def prepare(group,stage,export=False,pair_limit=None):
    os.environ['TT_VISIBLE_DEVICES']='0';os.environ['JAX_PLATFORMS']='tt,cpu' if export else 'cpu'
    directory=DATA/'decplm'/'contacts'/group/'diagnostics'/(stage if pair_limit is None else f'{stage}-pairs-{pair_limit}');directory.mkdir(parents=True,exist_ok=True)
    lock=None
    if export:
        tmp=directory/f'tmp-{os.getpid()}';tmp.mkdir();os.environ['TMPDIR']=str(tmp)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
        lock=device_lock_path().open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import jax
    jax.devices('cpu')
    if export:
        from .jax_linalg import install_tt_lowerings
        from .jax_mjx_compat import install
        install_tt_lowerings();install()
    function,labels=setup(group,stage,'tt' if export else 'cpu',pair_limit)
    source=directory.parent.parent
    if export:
        from tt_jax import codegen_py
        values=np.load(source/'input-3.npz')
        codegen_py(function,*[jax.device_put(values[name],jax.devices('tt')[0]) for name in ('position','rotation')],
                   compiler_options={'optimization_level':0,'math_fidelity':'hifi4','fp32_dest_acc_en':'true'},export_path=str(directory/'codegen'))
    else:
        compiled=jax.jit(function,backend='cpu')
        for case in (0,3,4):
            values=np.load(source/f'input-{case}.npz');outputs=compiled(values['position'],values['rotation'])
            np.savez(directory/f'reference-{case}.npz',**{name:np.asarray(value) for name,value in zip(labels,outputs)})
            print('REFERENCE',case,list(zip(labels,[x.shape for x in outputs])),flush=True)
    write_json(directory/'contract.json',{'labels':labels,'group':group,'stage':stage,'pair_limit':pair_limit,'task_success':False,'checked_at':now()})
    if lock:lock.close()


def run(group,stage,large_repeat=False,pair_limit=None):
    os.environ['TT_VISIBLE_DEVICES']='0'
    import torch,ttnn
    torch.set_num_threads(1)
    from .decplm_world import Program
    from .generated_runtime import device_only
    directory=DATA/'decplm'/'contacts'/group/'diagnostics'/(stage if pair_limit is None else f'{stage}-pairs-{pair_limit}');graph=directory/'codegen/graph_0'
    sys.path.insert(0,str(graph));import utils
    report={'group':group,'stage':stage,'cases':[],'task_success':False,'scope':'Intermediate numerical diagnostic; not contact validation'}
    device=None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED);program=Program(graph,utils)
            if large_repeat:
                from .large_repeat_runtime import install
                install(program.module)
            labels=read_json(directory/'contract.json')['labels']
            for case in (0,3,4):
                source=np.load(directory.parent.parent/f'input-{case}.npz')
                inputs=[ttnn.from_torch(torch.from_numpy(source[name]),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for name in ('position','rotation')]
                with device_only(utils):outputs=program(inputs)
                def numpy(value):
                    host=ttnn.to_torch(value)
                    if host.dtype==torch.bfloat16:host=host.float()
                    return host.numpy()
                actual={name:numpy(value) for name,value in zip(labels,outputs)}
                np.savez(directory/f'actual-{case}.npz',**actual);reference=np.load(directory/f'reference-{case}.npz');errors={}
                for name,value in actual.items():
                    expected=reference[name]
                    delta=np.not_equal(value,expected) if value.dtype.kind=='b' else abs(value.astype('float64')-expected)
                    finite=np.isfinite(delta);error=float(np.max(delta[finite],initial=0))
                    errors[name]={'max_error':error,'nonfinite_differences':int((~finite).sum()),'shape':list(value.shape)}
                report['cases'].append({'case':case,'errors':errors});print('CASE',case,errors,flush=True)
        finally:
            write_json(directory/'native.json',report)
            if device is not None:ttnn.close_mesh_device(device)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['reference','export','run']);parser.add_argument('--group',default='g27')
    parser.add_argument('--stage',choices=['prefix','face','manifold','projection','edge','selected'],default='prefix')
    parser.add_argument('--large-repeat',action='store_true');parser.add_argument('--pair-limit',type=int);args=parser.parse_args()
    if args.pair_limit is not None and args.pair_limit<1:parser.error('--pair-limit must be positive')
    if args.mode=='run':run(args.group,args.stage,args.large_repeat,args.pair_limit)
    else:prepare(args.group,args.stage,args.mode=='export',args.pair_limit)
