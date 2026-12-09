"""Direct device geometry/contact wiring and complete expanded scene layout.

The native stage never invokes CPU physics. A separate CPU process audits the
saved actual device inputs/outputs after the physical worker has closed.
"""
import argparse
import fcntl
import os
from pathlib import Path
import sys

import numpy as np

from .storage import ROOT, DATA, read_json, write_json, now, device_lock_path
from .decplm_parameter_world import digest
from .mujoco_cbox_layout import CAPACITY, expanded_layout


def directory():
    return DATA / 'decplm/mujoco-adaptive/cbox-scene-v1'


def sources():
    root = DATA / 'decplm'
    files = [Path(__file__), ROOT/'tt_isaac/mujoco_cbox_layout.py',
        ROOT/'tt_isaac/kernels/mujoco_cbox_geometry_reader.cpp',
        ROOT/'tt_isaac/decplm_world.py', ROOT/'tt_isaac/generated_runtime.py',
        root/'runtime/schema.json', root/'runtime/initial.npz', root/'scene-mjx.mjb',
        root/'pipeline/flat2d/export-contract.json', root/'pipeline/flat2d/kinematics/graph_0/main.py']
    files += [root/f'pipeline/flat2d/native-case{i}.json' for i in range(3)]
    from .mujoco_cbox_device import checked, directory as detector_directory
    detector = checked()
    files += [Path(p) for p in detector['sources_sha256']]
    files += [detector_directory()/n for n in ('reference.json', 'all-cases.npz', 'device-contract.json', 'native.json', 'native-output.npz')]
    return {str(p): digest(p) for p in files}


def prepare():
    import mujoco
    from .mujoco_cbox_status import status
    if mujoco.__version__ != '3.3.2' or not status(ROOT/'outputs/tt_isaac')['native_verified']:
        raise ValueError('Require pinned CPU runtime and actual complete detector native proof')
    folder = directory(); folder.mkdir(parents=True, exist_ok=True)
    if (folder/'contract.json').exists():
        raise FileExistsError('Preserve previous scene contact contract')
    root = DATA/'decplm'; schema = read_json(root/'runtime/schema.json')
    expanded, indices, rows, extra, old_to_new = expanded_layout(schema)
    group = next(g for g in schema['groups'] if g['id'] == 'g14')
    new_group = next(g for g in expanded['groups'] if g['id'] == 'g14')
    m = mujoco.MjModel.from_binary_path(str(root/'scene-mjx.mjb'))
    with np.load(root/'runtime/initial.npz') as a:
        original = {k: a[k].copy() for k in a.files}
    pairs = original[str(schema['names']['contact.geom'])][group['contact_start']:group['contact_stop']:4]
    metadata = np.zeros((len(pairs), 16), dtype='uint32'); metadata[:, :2] = pairs
    constants = np.c_[m.geom_size[pairs[:, 0]], m.geom_size[pairs[:, 1]], np.zeros(len(pairs))]
    if np.any(m.geom_margin) or np.any(m.geom_gap) or np.any(m.pair_margin):
        raise ValueError('Original scene zero collision margin contract changed')
    metadata[:, 2:] = constants.astype('float64').view('uint32').reshape(len(pairs), 14)
    cases = []; recorded = {}
    for step in (1,32,400,450,460,461,462,463,476,526,550,600,800,1000,1200):
        path = root/'rollouts/mujoco-policy-ground-01/physics'/f'step-{step:05d}.npz'
        recorded[str(path)] = digest(path)
        with np.load(path) as a:
            path_out = folder/f'input-{len(cases)}.npz'
            np.savez(path_out, position=a['after_geom_xpos'], rotation=a['after_geom_xmat'], metadata=metadata)
            cases.append(dict(case=len(cases), kind='recorded-native-geometry', step=step, file=path_out.name))
    for step in (461,462,476,600,1200):
        path = root/'rollouts/mujoco-policy-ground-01/physics'/f'step-{step:05d}.npz'
        with np.load(path) as a:
            path_out = folder/f'input-{len(cases)}.npz'
            np.savez(path_out, qpos=a['before_qpos'], metadata=metadata)
            cases.append(dict(case=len(cases), kind='native-kinematics', step=step, file=path_out.name))
    from .mujoco_cbox_device import directory as detector_directory
    with np.load(detector_directory()/'all-cases.npz') as a:
        counts = np.isfinite(a['expected'][:,:,0]).sum(axis=1)
        for count in (8,9):
            index = int(np.flatnonzero(counts == count)[0]); x = a['inputs'][index]
            p = np.zeros((m.ngeom,3), dtype='float32')
            r = np.broadcast_to(np.eye(3,dtype='float32'),(m.ngeom,3,3)).copy()
            first, second = pairs[0];p[first] = x[:3];p[second] = x[15:18]
            r[first] = x[3:12].reshape(3,3);r[second] = x[18:27].reshape(3,3)
            meta = metadata.copy();meta[0,2:] = np.r_[x[12:15],x[27:30],x[30]].astype('float64').view('uint32')
            path_out = folder/f'input-{len(cases)}.npz'
            np.savez(path_out,position=p,rotation=r,metadata=meta)
            cases.append(dict(case=len(cases),kind='capacity-witness',original_detector_case=index,minimum_contacts=count,file=path_out.name))
    # Full contact/constraint/observation address proof; old metadata stays intact.
    expanded_arrays = {}
    for name, leaf in schema['names'].items():
        key = str(leaf)
        if key not in original: continue
        value = original[key]
        if name.startswith('contact.') and value.size:
            value = value[indices].copy()
            if name == 'contact.dist': value[extra] = 1
            elif name == 'contact.pos': value[extra] = 0
            elif name == 'contact.frame': value[extra] = np.eye(3)
        elif name.startswith('efc_') and value.shape and value.shape[0] == len(rows)-len(extra)*3:
            value = value[rows].copy()
        expanded_arrays[key] = value
    np.savez(folder/'layout.npz',indices=indices,rows=rows,extra=extra,old_to_new=old_to_new,pairs=pairs,metadata=metadata)
    np.savez(folder/'initial-expanded.npz',**expanded_arrays)
    write_json(folder/'schema-expanded.json',expanded)
    contract = dict(state='prepared',passed=True,capacity=CAPACITY,original_contact_slots=len(indices)-len(extra),
        contact_slots=len(indices),constraint_rows=len(rows),limit_rows=36,box_pairs=len(pairs),
        box_contact_slots=new_group['contact_stop']-new_group['contact_start'],added_slots=len(extra),
        all_original_pairs_preserved=True,all_original_joint_rows_preserved=True,
        sources_sha256=sources(),recorded_sources_sha256=recorded,cases=cases,
        files_sha256={p.name:digest(p) for p in folder.iterdir() if p.suffix in ('.npz','.json')},
        full_physics_integration_verified=False,task_success=False,checked_at=now())
    write_json(folder/'contract.json',contract)
    print('CBOX_SCENE_PREPARED',len(cases),contract['contact_slots'],contract['constraint_rows'],flush=True)
    return contract


def checked():
    folder = directory(); c = read_json(folder/'contract.json',{})
    if not c.get('passed') or c.get('capacity') != 50 or c.get('sources_sha256') != sources():
        raise ValueError('Require current complete scene layout/kernel contract')
    for p, sha in c['recorded_sources_sha256'].items():
        if not Path(p).is_file() or digest(p) != sha: raise ValueError('Recorded source changed')
    for name, sha in c['files_sha256'].items():
        if Path(name).name != name or not (folder/name).is_file() or digest(folder/name) != sha:
            raise ValueError('Scene input/layout changed')
    return c


class DeviceBoxContacts:
    """Uncaptured device-only detector returning every contact to TTNN arrays."""
    def __init__(self, device, utils, metadata):
        import torch, ttnn
        self.device, self.utils, self.tt = device, utils, ttnn
        self.pairs = len(metadata)
        self.metadata = ttnn.from_torch(torch.from_numpy(metadata.copy()),dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
        self.outputs = [ttnn.from_torch(torch.zeros((self.pairs,width),dtype=dtype),dtype=tdtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,device=device) for width,dtype,tdtype in
            ((64,torch.float32,ttnn.float32),(160,torch.float32,ttnn.float32),(480,torch.float32,ttnn.float32),(8,torch.uint32,ttnn.uint32))]

    def __call__(self, position, rotation):
        tt = self.tt
        if tuple(position.shape) != (118,3) or tuple(rotation.shape) != (118,3,3):
            raise ValueError('Use complete original native geometry arrays')
        if position.dtype != tt.float32 or rotation.dtype != tt.float32:
            raise ValueError('Native geometry must preserve FP32')
        position = tt.to_layout(position,tt.ROW_MAJOR_LAYOUT)
        rotation = tt.to_layout(rotation,tt.ROW_MAJOR_LAYOUT)
        tensors = [position,rotation,self.metadata,*self.outputs]
        grid = self.device.compute_with_storage_grid_size(); n = min(grid.x*grid.y,self.pairs,120)
        coords = [tt.CoreCoord(i%grid.x,i//grid.x) for i in range(n)]
        cores = tt.CoreRangeSet([tt.CoreRange(p,p) for p in coords]); args = tt.RuntimeArgs()
        for i,p in enumerate(coords): args[p.x][p.y] = [t.buffer_address() for t in tensors]+[i,n,self.pairs]
        accessors = [v for t in tensors for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel = tt.KernelDescriptor(kernel_source=str(ROOT/'tt_isaac/kernels/mujoco_cbox_geometry_reader.cpp'),core_ranges=cores,
            compiler_include_paths=[str(ROOT/'tt_isaac/kernels')],compile_time_args=accessors,runtime_args=args,config=tt.ReaderConfigDescriptor())
        cb = tt.CBDescriptor(total_size=32768,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=0,data_format=tt.uint32,page_size=4096)])
        tt.generic_op(tensors,tt.ProgramDescriptor(kernels=[kernel],cbs=[cb],semaphores=[]))
        # Strip only padding after the full50-point buffers, entirely on device.
        dist,pos,frame = [tt.slice(t,[0,0],[self.pairs,width],[1,1]) for t,width in zip(self.outputs,(50,150,450))]
        return [tt.reshape(dist,(self.pairs*50,)),tt.reshape(pos,(self.pairs*50,3)),tt.reshape(frame,(self.pairs*50,3,3))]


def native():
    c = checked(); folder = directory(); path = folder/'native.json'
    if path.exists(): raise FileExistsError('Preserve preceding physical scene contact proof')
    os.environ['TT_VISIBLE_DEVICES'] = '0'
    report = dict(state='initializing',passed=False,pid=os.getpid(),cases=[],contract_sha256=digest(folder/'contract.json'),
        physics_cpu_fallback=False,full_physics_integration_verified=False,task_success=False,started_at=now())
    device = None
    with device_lock_path().open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            import torch,ttnn
            torch.set_num_threads(1)
            from .decplm_world import Program
            from .generated_runtime import device_only
            sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
            device = utils.DeviceGetter.get_device((1,1),fabric_config=ttnn.FabricConfig.DISABLED)
            info = next(v for v in read_json(DATA/'decplm/pipeline/flat2d/export-contract.json')['stages'] if v['name']=='kinematics')
            program = Program(DATA/'decplm/pipeline/flat2d/kinematics/graph_0',utils)
            for i in range(3):
                old = read_json(DATA/f'decplm/pipeline/flat2d/native-case{i}.json')
                if not old.get('passed') or next(v for v in old['stages'] if v['name']=='kinematics')['graph_sha256'] != program.graph_sha256:
                    raise ValueError('Kinematics proof stale')
            def upload(x):
                return ttnn.from_torch(torch.from_numpy(np.asarray(x,dtype='float32').copy()),dtype=ttnn.float32,layout=ttnn.ROW_MAJOR_LAYOUT,device=device)
            last_detector = None; last_metadata = None
            for case in c['cases']:
                with np.load(folder/case['file']) as a: inputs = {k:a[k].copy() for k in a.files}
                if last_metadata is None or not np.array_equal(last_metadata,inputs['metadata']):
                    detector = DeviceBoxContacts(device,utils,inputs['metadata']);last_metadata = inputs['metadata'];last_detector = detector
                else: detector = last_detector
                if case['kind'] == 'native-kinematics':
                    qpos = upload(inputs['qpos'])
                    with device_only(utils): result = program([qpos])
                    values = dict(zip(info['output_names'],result));position,rotation = values['geom_xpos'],values['geom_xmat']
                else: position,rotation = upload(inputs['position']),upload(inputs['rotation'])
                # No geometry readback between the kinematics and contact calls.
                with device_only(utils): output = detector(position,rotation)
                ttnn.synchronize_device(device)
                actual = {name:ttnn.to_torch(tensor).numpy().copy() for name,tensor in zip(('dist','pos','frame'),output)}
                actual.update(position=ttnn.to_torch(position).numpy().copy(),rotation=ttnn.to_torch(rotation).numpy().copy(),
                    counts=ttnn.to_torch(detector.outputs[3]).numpy().copy(),metadata=inputs['metadata'])
                file = folder/f"actual-{case['case']}.npz";np.savez(file,**actual)
                row = dict(**case,output_file=file.name,output_sha256=digest(file),direct_device_geometry=True,
                    maximum_contacts=int(actual['counts'][:,0].max()),cores=min(103,device.compute_with_storage_grid_size().x*device.compute_with_storage_grid_size().y))
                report['cases'].append(row);report['state']='running';write_json(path,report)
                print('CBOX_SCENE_NATIVE',case['case'],case['kind'],row['maximum_contacts'],flush=True)
            report.update(state='awaiting-independent-cpu-audit',native_outputs_recorded=True)
        except BaseException as error:
            report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
        finally:
            if device is not None:
                import ttnn
                ttnn.close_mesh_device(device)
            write_json(path,{**report,'checked_at':now()})
    return report


def audit():
    import mujoco
    if mujoco.__version__ != '3.3.2': raise ValueError('Pinned independent C3.3.2 oracle required')
    c = checked(); folder = directory(); native_report = read_json(folder/'native.json',{})
    if native_report.get('state') != 'awaiting-independent-cpu-audit' or native_report.get('contract_sha256') != digest(folder/'contract.json'):
        raise ValueError('Require complete actual native outputs')
    if [r['case'] for r in native_report['cases']] != [r['case'] for r in c['cases']]:
        raise ValueError('Every declared native case must be recorded')
    path = folder/'audit.json'
    if path.exists(): raise FileExistsError('Preserve independent scene audit')
    xml = '<mujoco><option gravity="0 0 0"/><worldbody><body><freejoint/><geom name="a" type="box" size="1 1 1"/></body><body><freejoint/><geom name="b" type="box" size="1 1 1"/></body></worldbody><contact><pair geom1="a" geom2="b" condim="3"/></contact></mujoco>'
    model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model);mujoco.mj_forward(model,data)
    report = dict(state='running',passed=False,contract_sha256=digest(folder/'contract.json'),native_sha256=digest(folder/'native.json'),
        cases=[],full_physics_integration_verified=False,task_success=False,physics_cpu_fallback=False)
    try:
        for row in native_report['cases']:
            file = folder/row['output_file']
            if digest(file) != row['output_sha256']: raise ValueError('Native raw output changed')
            with np.load(file) as a: actual = {k:a[k].copy() for k in a.files}
            meta = actual['metadata']; constants = meta[:,2:].copy().view('float64').reshape(len(meta),7)
            dist=np.ones((103,50),dtype='float32'); pos=np.zeros((103,50,3),dtype='float32')
            frame=np.broadcast_to(np.eye(3,dtype='float32'),(103,50,3,3)).copy(); counts=[]
            for i,(first,second) in enumerate(meta[:,:2]):
                model.geom_size[:]=constants[i,:6].reshape(2,3);model.geom_rbound[:]=np.linalg.norm(model.geom_size,axis=1)
                model.pair_margin[0]=constants[i,6]
                data.geom_xpos[:]=actual['position'][[first,second]]
                data.geom_xmat[:]=actual['rotation'][[first,second]].reshape(2,9)
                mujoco.mj_collision(model,data); n=data.ncon;counts.append(n)
                dist[i,:n]=data.contact.dist;pos[i,:n]=data.contact.pos;frame[i,:n]=data.contact.frame.reshape(n,3,3)
            expected=dict(dist=dist.reshape(-1),pos=pos.reshape(-1,3),frame=frame.reshape(-1,3,3))
            errors={name:float(abs(actual[name]-value).max()) for name,value in expected.items()}
            np.testing.assert_array_equal(actual['counts'][:,0],counts)
            for name,value in expected.items(): np.testing.assert_array_equal(actual[name],value,err_msg=f'{row["case"]} {name}')
            if row['kind']=='capacity-witness' and counts[0] < row['minimum_contacts']:
                raise AssertionError('Full capacity witness lost contacts during FP32 geometry conversion')
            report['cases'].append(dict(case=row['case'],kind=row['kind'],passed=True,pairs=103,maximum_contacts=max(counts),errors=errors,
                unused_slots_exact=True,output_sha256=row['output_sha256']))
            print('CBOX_SCENE_AUDIT',row['case'],max(counts),errors,flush=True)
        report.update(state='checked',passed=True,device_geometry_to_contacts_verified=True,box_pairs_checked=103*len(report['cases']))
    except BaseException as error:
        report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally: write_json(path,{**report,'checked_at':now()})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','native','audit']);args=parser.parse_args()
    {'prepare':prepare,'native':native,'audit':audit}[args.mode]()
