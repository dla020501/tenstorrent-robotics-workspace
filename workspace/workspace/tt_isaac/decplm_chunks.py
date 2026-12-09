"""Fixed-size narrowphase batches, retaining every original candidate pair.

This is an opt-in compiler/validation path. It does not replace the integrated
world until native and connected tests pass. Only binary dispatch flags may
leave the device; pair IDs and geometry remain device arrays at runtime.
"""
import argparse
import hashlib
import os
import numpy as np
from .storage import DATA, now, read_json, write_json


def plan(groups, width=8):
    if width < 1:
        raise ValueError('Chunk width must be positive')
    result = []; offset = 0
    for group in groups:
        for start in range(0, group['pair_count'], width):
            stop = min(start + width, group['pair_count'])
            result.append({'group': group['id'], 'pair_start': offset + start,
                           'pair_stop': offset + stop,
                           'contact_start': group['contact_start'] + start * group['slots_per_pair'],
                           'contact_stop': group['contact_start'] + stop * group['slots_per_pair']})
        offset += group['pair_count']
    return result


def dispatch_function(chunks):
    import jax.numpy as jnp
    pair_count=max(c['pair_stop'] for c in chunks)
    membership=np.zeros((len(chunks),pair_count),dtype='float32')
    for index,chunk in enumerate(chunks):
        membership[index,chunk['pair_start']:chunk['pair_stop']]=1
    def dispatch(possible):
        # These intervals are static model metadata. Do not read per-pair bits
        # on the host, or use tensor-index slices that hide a host readback.
        # One masked reduction also avoids hundreds of separate Python/kernel
        # launches. Binary inputs sum to at most width, exactly in FP32.
        return ((jnp.asarray(membership)@possible.astype(jnp.float32)>0).astype(jnp.uint32),)
    return dispatch


def padded_pairs(pairs, chunk, width):
    selected = pairs[chunk['pair_start']:chunk['pair_stop']]
    if not 0 < len(selected) <= width:
        raise ValueError('Invalid chunk interval')
    return np.concatenate((selected, np.repeat(selected[-1:], width-len(selected), axis=0)))


def dispatch_samples(chunks, pair_count):
    """Binary-coded intervals detect every flag permutation in O(log N) runs."""
    samples=[np.zeros(pair_count,dtype='uint32'),np.ones(pair_count,dtype='uint32')]
    for bit in range(max(1,len(chunks).bit_length())):
        sample=np.zeros(pair_count,dtype='uint32')
        for index,chunk in enumerate(chunks):
            sample[chunk['pair_start']:chunk['pair_stop']]=(index>>bit)&1
        samples.append(sample)
    rng=np.random.default_rng(1403)
    samples.extend(rng.integers(0,2,pair_count,dtype='uint32') for _ in range(4))
    return samples


def check_native_manifolds(actual, expected, slots):
    """Same per-pair, unordered 1e-4 gate as the existing whole-group ports."""
    import itertools
    if not all(np.isfinite(a).all() for a in actual):raise AssertionError('Non-finite native contact')
    errors=[float(np.max(abs(a-e))) for a,e in zip(actual,expected)]
    if errors[0]>=1e-4:raise AssertionError(('All contact distances',errors))
    active_errors=np.zeros(3)
    for begin in range(0,len(actual[0]),slots):
        ai=np.flatnonzero(actual[0][begin:begin+slots]<.001)+begin
        bi=np.flatnonzero(expected[0][begin:begin+slots]<.001)+begin
        if len(ai)!=len(bi):raise AssertionError('Native/CPU active contact counts differ')
        if not len(ai):continue
        distances=np.linalg.norm(actual[1][ai,None,:]-expected[1][None,bi,:],axis=-1)
        order=min(itertools.permutations(range(len(bi))),key=lambda p:max(distances[j,k] for j,k in enumerate(p)))
        ids=bi[list(order)]
        active_errors=np.maximum(active_errors,[float(abs(a[ai]-e[ids]).max()) for a,e in zip(actual,expected)])
    if np.max(active_errors)>=1e-4:raise AssertionError(('Native active manifold mismatch',active_errors.tolist()))
    return errors,active_errors.tolist()


def context(width):
    import jax
    import mujoco
    from mujoco import mjx
    from mujoco.mjx._src import collision_driver as driver
    from .convex_geometry import rebuild_convex_geometry
    from .decplm_broadphase import metadata
    root = DATA/'decplm'; schema = read_json(root/'runtime/schema.json')
    m = mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    with jax.default_device(jax.devices('cpu')[0]):
        model, _ = rebuild_convex_geometry(mjx.put_model(m)); template = mjx.make_data(m)
        _, groups, pairs = metadata(model, template)
    if groups != schema['groups']:
        raise ValueError('Chunk plan differs from integrated model pair/slot order')
    keys = {f'g{i}': key for i, key in enumerate(driver._geom_groups(model))}
    directory = root/'chunks'/str(width); directory.mkdir(parents=True, exist_ok=True)
    return root, directory, model, template, groups, pairs, keys


def collision_function(model, template, key):
    from mujoco.mjx._src import collision_driver as driver
    from .jax_manifold import unique_contacts
    collision = driver._COLLISION_FUNC[key.types]
    cleanup = collision.ncon > 1 and (7 in key.types or tuple(key.types) == (6,6))
    def collide(position, rotation, geom):
        values = collision(model, template.replace(geom_xpos=position, geom_xmat=rotation), key, geom)
        return unique_contacts(*values, slots_per_pair=collision.ncon) if cleanup else values
    return collide


def prepare(width=8, identifiers=('g15',), export=False):
    os.environ['TT_VISIBLE_DEVICES'] = '0'
    os.environ['JAX_PLATFORMS'] = 'tt,cpu' if export else 'cpu'
    lock = None
    if export:
        import fcntl, site
        from .storage import device_lock_path
        directory = DATA/'decplm/chunks'/str(width)
        temporary = directory/f'tmp-{os.getpid()}'; temporary.mkdir(parents=True, exist_ok=True)
        os.environ['TMPDIR'] = str(temporary)
        site.addsitedir('/opt/venvs/forge/lib/python3.12/site-packages')
        lock = device_lock_path().open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import jax
    import jax.numpy as jnp
    root, directory, model, template, groups, pairs, keys = context(width)
    if not set(identifiers) <= set(keys):
        raise ValueError('Unknown collision group')
    chunks = plan(groups, width); dispatch = dispatch_function(chunks)
    from .convex_geometry import POLICY as HULL_POLICY
    from .jax_manifold import POLICY as MANIFOLD_POLICY
    contract = {'width': width, 'groups': list(identifiers), 'chunks': chunks,
                'original_pairs': len(pairs), 'original_contact_slots': int(template.ncon),
                'model_sha256': hashlib.sha256((root/'scene-mjx.mjb').read_bytes()).hexdigest(),
                'pairs_sha256': hashlib.sha256(pairs.tobytes()).hexdigest(),
                'convex_geometry_policy': HULL_POLICY, 'manifold_policy': MANIFOLD_POLICY,
                'dispatch_formulation':'static-membership-fp32-matvec-v1',
                'task_success': False, 'integrated': False, 'checked_at': now()}
    np.savez(directory/'pairs.npz', pairs=pairs)
    write_json(directory/'contract.json', contract)
    if export:
        previous=read_json(directory/'native.json',{})
        if previous.get('passed'):write_json(directory/'native.previous.json',previous)
        write_json(directory/'native.json',{'passed':False,'state':'needs_revalidation',
                   'groups':list(identifiers),'task_success':False,'integrated':False,'checked_at':now()})
        from .jax_linalg import install_tt_lowerings
        from .jax_mjx_compat import install
        install_tt_lowerings(); install()
        from tt_jax import codegen_py
        device = jax.devices('tt')[0]
        options = {'optimization_level':0, 'math_fidelity':'hifi4', 'fp32_dest_acc_en':'true'}
        codegen_py(dispatch, jax.device_put(np.zeros(len(pairs),dtype='uint32'),device),
                   compiler_options=options, export_path=str(directory/'dispatch/codegen'))
        for identifier in identifiers:
            alias = {'g0':'g0','g5':'plane-sphere','g14':'box-box'}.get(identifier,identifier)
            fixture = np.load(root/'contacts'/alias/'input-0.npz')
            chunk = next(c for c in chunks if c['group']==identifier)
            values = [fixture['position'], fixture['rotation'], padded_pairs(pairs,chunk,width)]
            print('EXPORT_CHUNK',identifier,flush=True)
            codegen_py(collision_function(model,template,keys[identifier]),
                       *[jax.device_put(x,device) for x in values], compiler_options=options,
                       export_path=str(directory/identifier/'codegen'))
        write_json(directory/'export.json',{**contract,'state':'exported','passed':False})
        lock.close()
        return
    compiled_dispatch = jax.jit(dispatch,backend='cpu')
    # Exercise every interval and boundary independently; flag positions must
    # not follow shape-group flags or an incorrect condim ordering.
    samples = dispatch_samples(chunks,len(pairs))
    for possible in samples:
        flags = np.asarray(compiled_dispatch(jnp.asarray(possible))[0])
        expected = np.array([np.any(possible[c['pair_start']:c['pair_stop']]) for c in chunks],dtype='uint32')
        np.testing.assert_array_equal(flags,expected)
    for index in (0, len(pairs)-1):
        possible = np.zeros(len(pairs),dtype='uint32'); possible[index]=1
        flags = np.asarray(compiled_dispatch(possible)[0])
        assert flags.sum()==1 and flags[next(i for i,c in enumerate(chunks) if c['pair_start']<=index<c['pair_stop'])]
    cases = []
    from .decplm_broadphase import function_for
    import mujoco
    m = mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    broadphase, margin = function_for(m,groups,pairs)
    broadphase = jax.jit(broadphase,backend='cpu')
    for identifier in identifiers:
        key = keys[identifier]; group = next(g for g in groups if g['id']==identifier)
        alias = {'g0':'g0','g5':'plane-sphere','g14':'box-box'}.get(identifier,identifier)
        source = root/'contacts'/alias
        compiled = jax.jit(collision_function(model,template,key),backend='cpu')
        selected_chunks = [(i,c) for i,c in enumerate(chunks) if c['group']==identifier]
        output = directory/identifier; output.mkdir(exist_ok=True)
        for path in sorted(source.glob('input-*.npz')):
            fixture = np.load(path); position, rotation = fixture['position'], fixture['rotation']
            expected = np.load(source/path.name.replace('input-','reference-'))
            possible = np.asarray(broadphase(position,rotation)[0]); flags = np.asarray(compiled_dispatch(possible)[0])
            retained = np.zeros(group['pair_count'],dtype=bool); work = 0
            for index,chunk in selected_chunks:
                if not flags[index]: continue
                geom = padded_pairs(pairs,chunk,width)
                result = compiled(position,rotation,geom)
                size = chunk['contact_stop']-chunk['contact_start']
                begin = chunk['contact_start']-group['contact_start']; end = begin+size
                # Preserve all returned slots, including inactive manifold
                # entries. Native tests later use these same saved fixtures.
                for n,value in enumerate(result):
                    np.testing.assert_allclose(np.asarray(value)[:size],expected[str(n)][begin:end],rtol=1e-5,atol=1e-5,
                                               err_msg=f'{identifier} {path.name} chunk {index} output {n}')
                first = (begin//group['slots_per_pair']); last = ((end)//group['slots_per_pair'])
                retained[first:last]=True; work+=len(geom)
                name = f'{path.stem}-chunk-{index}'
                np.savez(output/f'{name}-inputs.npz',position=position,rotation=rotation,pairs=geom)
                np.savez(output/f'{name}-reference.npz',**{str(n):np.asarray(value) for n,value in enumerate(result)})
            group_offset = sum(g['pair_count'] for g in groups[:groups.index(group)])
            positive = possible[group_offset:group_offset+group['pair_count']].astype(bool)
            assert np.all(retained[positive]), 'Lost an original AABB-positive pair'
            omitted = np.repeat(~retained,group['slots_per_pair'])
            if np.any(expected['0'][omitted] < margin):
                raise AssertionError('Skipped chunk contains a contact inside conservative margin')
            case = {'group':identifier,'fixture':path.stem,'full_pairs':group['pair_count'],
                    'positive_pairs':int(positive.sum()),'executed_padded_pairs':work,
                    'all_positive_pairs_retained':True,'omitted_contacts_outside_margin':True}
            cases.append(case); print('REFERENCE_CHUNK',case,flush=True)
    write_json(directory/'reference.json',{**contract,'passed':True,'state':'passed','cases':cases,
               'dispatch_cases':len(samples)+2,
               'scope':'CPU collision/slot equivalence and conservative skipping; no native speed or task claim'})


def run(width=8):
    """Validate emitted programs eagerly; no integrated/speed claim follows."""
    os.environ['TT_VISIBLE_DEVICES']='0'
    import fcntl, sys, time
    import torch
    torch.set_num_threads(1)
    import ttnn
    from .storage import device_lock_path
    from .decplm_world import Program
    from .generated_runtime import device_only, RUNTIME_AUDIT_VERSION
    directory=DATA/'decplm/chunks'/str(width)
    reference=read_json(directory/'reference.json',{})
    exported=read_json(directory/'export.json',{})
    if not reference.get('passed') or not exported:
        raise ValueError('Chunk CPU references and exports must be complete')
    if not set(exported.get('groups',[])) <= set(reference.get('groups',[])):
        raise ValueError('Exported chunk groups lack CPU references')
    for key in ('width','model_sha256','pairs_sha256','convex_geometry_policy','manifold_policy','chunks','dispatch_formulation'):
        if reference.get(key)!=exported.get(key):raise ValueError('Chunk reference/export mismatch: '+key)
    model=DATA/'decplm/scene-mjx.mjb'
    if hashlib.sha256(model.read_bytes()).hexdigest()!=reference['model_sha256']:
        raise ValueError('Chunk model changed')
    graph=directory/'dispatch/codegen/graph_0';sys.path.insert(0,str(graph));import utils
    report={'component':'chunk-narrowphase','passed':False,'state':'running','task_success':False,
            'integrated':False,'width':width,'cases':[],'graphs_sha256':{},
            'groups':exported['groups'],
            'runtime_audit_version':RUNTIME_AUDIT_VERSION,
            'scope':'Isolated native dispatch and narrowphase vs CPU/full-group fixtures; no task or speed claim'}
    device=None;started=time.perf_counter()
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            device=utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            def upload(value):
                dtype=ttnn.uint32 if value.dtype==np.uint32 else ttnn.int32 if value.dtype.kind in 'iu' else ttnn.float32
                return ttnn.from_torch(torch.from_numpy(np.asarray(value).copy()),dtype=dtype,
                                      layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            dispatch=Program(graph,utils);report['graphs_sha256']['dispatch']=dispatch.graph_sha256
            pairs=np.load(directory/'pairs.npz')['pairs'];chunks=exported['chunks']
            patterns=dispatch_samples(chunks,len(pairs))
            dispatch_times=[]
            for sample in patterns:
                tensor=upload(sample)
                begin=time.perf_counter()
                with device_only(utils):values=dispatch([tensor])
                ttnn.synchronize_device(device);dispatch_times.append(time.perf_counter()-begin)
                actual=ttnn.to_torch(values[0]).numpy().reshape(-1)
                expected=np.array([np.any(sample[c['pair_start']:c['pair_stop']]) for c in chunks],dtype='uint32')
                np.testing.assert_array_equal(actual,expected)
                assert ttnn.is_tensor_storage_on_device(values[0])
            report['dispatch_cases']=len(patterns)
            report['dispatch_wall_seconds']=dispatch_times
            for identifier in exported['groups']:
                program=Program(directory/identifier/'codegen/graph_0',utils)
                report['graphs_sha256'][identifier]=program.graph_sha256
                fixtures=sorted((directory/identifier).glob('*-inputs.npz'))
                if not fixtures:raise ValueError('No active chunk fixture for '+identifier)
                for path in fixtures:
                    source=np.load(path);reference_arrays=np.load(str(path).replace('-inputs.npz','-reference.npz'))
                    inputs=[upload(source[k]) for k in ('position','rotation','pairs')]
                    # Repeated execution also exercises changing pair-ID inputs
                    # in the same compiled program and cached constants.
                    for repeat in range(3):
                        begin=time.perf_counter()
                        with device_only(utils):outputs=program(inputs)
                        ttnn.synchronize_device(device);wall=time.perf_counter()-begin
                        actual=[ttnn.to_torch(output).numpy() for output in outputs]
                        expected=[reference_arrays[str(i)] for i in range(3)]
                        size=(len(actual[0])//width)
                        np.savez(str(path).replace('-inputs.npz','-actual.npz'),**{str(i):a for i,a in enumerate(actual)})
                        errors,active_errors=check_native_manifolds(actual,expected,size)
                        report['cases'].append({'group':identifier,'fixture':path.stem,'repeat':repeat,
                                                'max_errors':errors,'active_contact_max_errors':active_errors,
                                                'narrowphase_wall_seconds':wall,
                                                'dynamic_cpu_readback_blocked':True})
                    print('NATIVE_CHUNK',identifier,path.stem,flush=True)
                alias={'g0':'g0','g5':'plane-sphere','g14':'box-box'}.get(identifier,identifier)
                whole=Program(DATA/'decplm/contacts'/alias/'codegen/graph_0',utils)
                base=next((p for p in fixtures if p.stem.startswith('input-3-chunk-')),None)
                if base is not None:
                    source=np.load(base);full_inputs=[upload(source[k]) for k in ('position','rotation')]
                    chunk_inputs=[[upload(np.load(p)[k]) for k in ('position','rotation','pairs')]
                                  for p in fixtures if p.stem.startswith('input-3-chunk-')]
                    times={'whole_group':[],'active_chunks':[]}
                    for repeat in range(4):
                        for name in times:
                            begin=time.perf_counter()
                            with device_only(utils):
                                if name=='whole_group':whole(full_inputs)
                                else:
                                    for values in chunk_inputs:program(values)
                            ttnn.synchronize_device(device)
                            if repeat:times[name].append(time.perf_counter()-begin)
                    report.setdefault('isolated_timings',{})[identifier]={**times,
                        'scope':'Eager narrowphase only; excludes dispatch and contact assembly; no end-to-end speed claim'}
            report.update(passed=True,state='passed')
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}')
            raise
        finally:
            report.update(checked_at=now(),wall_seconds=time.perf_counter()-started)
            write_json(directory/'native.json',report)
            if device is not None:ttnn.close_mesh_device(device)


def pair_id_references(width=8, identifiers=('g15',)):
    """Activate one original pair in every chunk to test changing device IDs."""
    os.environ['TT_VISIBLE_DEVICES']='0';os.environ['JAX_PLATFORMS']='cpu'
    import jax
    root,directory,model,template,groups,pairs,keys=context(width)
    chunks=plan(groups,width);cases=[]
    for identifier in identifiers:
        key=keys[identifier];group=next(g for g in groups if g['id']==identifier)
        group_offset=sum(g['pair_count'] for g in groups[:groups.index(group)])
        group_pairs=pairs[group_offset:group_offset+group['pair_count']]
        compiled=jax.jit(collision_function(model,template,key),backend='cpu')
        base=np.load(root/'component-kinematics-metal-case0.npz')
        centers=[np.asarray(model.mesh_convex[key.data_ids[s]].vert).mean(0)
                 if int(key.types[s])==7 else np.zeros(3) for s in (0,1)]
        output=directory/identifier;output.mkdir(exist_ok=True)
        for index,chunk in enumerate(c for c in chunks if c['group']==identifier):
            geom=padded_pairs(pairs,chunk,width);first,second=geom[0]
            position=base['actual_2'].copy();rotation=base['actual_3'].copy()
            angle=.11*(index+1);c,s=np.cos(angle),np.sin(angle)
            rotation[first]=np.eye(3);rotation[second]=np.array([[c,-s,0],[s,c,0],[0,0,1]])
            position[second]=position[first]+rotation[first]@centers[0]-rotation[second]@centers[1]
            result=[np.asarray(x) for x in compiled(position,rotation,geom)]
            full=[np.asarray(x) for x in compiled(position,rotation,group_pairs)]
            size=chunk['contact_stop']-chunk['contact_start'];begin=chunk['contact_start']-group['contact_start']
            for a,e in zip(result,full):np.testing.assert_allclose(a[:size],e[begin:begin+size],rtol=1e-5,atol=1e-5)
            if not np.any(result[0][:group['slots_per_pair']]<0):
                raise AssertionError('Pair-ID fixture did not activate its intended original pair')
            name=f'pair-ids-{index:03d}'
            np.savez(output/f'{name}-inputs.npz',position=position,rotation=rotation,pairs=geom)
            np.savez(output/f'{name}-reference.npz',**{str(i):x for i,x in enumerate(result)})
            cases.append({'group':identifier,'chunk':index,'valid_pairs':size//group['slots_per_pair'],
                          'padded_pairs':len(geom),'first_original_pair':geom[0].tolist()})
            print('PAIR_ID_REFERENCE',cases[-1],flush=True)
    write_json(directory/'pair-id-reference.json',{'passed':True,'cases':cases,'checked_at':now(),
               'scope':'Static overlap fixtures for every original pair-ID batch; not policy or physical trajectories'})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['reference','export','run','pair-ids'])
    parser.add_argument('--width',type=int,default=8)
    parser.add_argument('--groups',nargs='+',default=['g15'])
    args=parser.parse_args()
    if args.mode=='run':run(args.width)
    elif args.mode=='pair-ids':pair_id_references(args.width,args.groups)
    else:prepare(args.width,args.groups,args.mode=='export')
