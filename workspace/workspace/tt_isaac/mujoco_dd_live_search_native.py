"""Live native Newton assembly/solve feeding DD matrix-vector products."""
import os,sys,fcntl,time
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,read_json,write_json,now,device_lock_path
from .decplm_parameter_world import digest
from .mujoco_g29_status import closed

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';root=DATA/'decplm/mujoco-adaptive';source=root/'newton-fp64-search-v1';folder=root/'dd-live-search-v1';folder.mkdir(exist_ok=True);path=folder/'native.json'
 if path.exists():raise FileExistsError(path)
 r=read_json(source/'reference.json');assert r['passed'] and closed(r['sources_sha256']);hashes={**r['sources_sha256'],str(source/'reference.json'):digest(source/'reference.json')}
 for p in (root/'newton-fp64-v1/native-active-v1.json',source/'native-parallel-v4.json'):
  evidence=read_json(p);assert evidence['passed'] and closed(evidence['sources_sha256']);hashes.update(evidence['sources_sha256']);hashes[str(p)]=digest(p)
 for name in ('mujoco_dd_live_search_native.py','mujoco_newton_fp64_active_runtime.py','mujoco_newton_raw_direction_runtime.py','mujoco_dd_raw_matvec_runtime.py','kernels/mujoco_dd_raw_matvec_reader.cpp','kernels/mujoco_dd_probe_writer.cpp','kernels/mujoco_dd_dot_compute_v2.cpp','mujoco_dd_difference_matvec_runtime.py','kernels/mujoco_dd_difference_matvec_reader.cpp','mujoco_dd_raw_dot_runtime.py','kernels/mujoco_dd_raw_dot_reader.cpp','mujoco_dd_gather_change_runtime.py','kernels/mujoco_dd_gather_change_reader.cpp','kernels/mujoco_dd_prepared_change_compute_v1.cpp','kernels/mujoco_dd_prepared_change_writer.cpp','mujoco_dd_prepared_change_graph.py','mujoco_dd_prepared_change_codegen.py','mujoco_dd_reduce_runtime.py','kernels/mujoco_dd_reduce_reader.cpp','kernels/mujoco_dd_reduce_compute_v1.cpp','mujoco_dd_contact_change_oracle.py','mujoco_dd_gather_limit_runtime.py','kernels/mujoco_dd_gather_limit_reader.cpp','kernels/mujoco_dd_limit_compute_v1.cpp','kernels/mujoco_dd_limit_writer.cpp','mujoco_dd_limit_graph.py','mujoco_dd_limit_codegen.py','mujoco_dd_change_graph.py','mujoco_dd_gather_objective_runtime.py','kernels/mujoco_dd_gather_objective_reader.cpp','kernels/mujoco_dd_objective_compute_v1.cpp','kernels/mujoco_dd_objective_writer.cpp','mujoco_dd_objective_graph.py','mujoco_dd_objective_codegen.py','mujoco_dd_candidate_select_runtime.py','kernels/mujoco_dd_candidate_select_reader.cpp','mujoco_dd_selected_finish_runtime.py','kernels/mujoco_dd_selected_partials_reader.cpp','mujoco_newton_fp64_parallel_search_runtime_v4.py','kernels/mujoco_newton_fp64_parallel_search_finish_v2_cached.cpp','kernels/mujoco_newton_fp64_parallel_search_v3.hpp'):
  p=ROOT/'tt_isaac'/name;hashes[str(p)]=digest(p)
 fixtures=[]
 for row in r['records']:
  p=source/row['file'];assert digest(p)==row['sha256'];hashes[str(p)]=digest(p)
  with np.load(p) as z:fixtures.append({k:z[k].copy() for k in z.files})
 report=dict(passed=False,state='running',sources_sha256=hashes,records=[],trace_allocation_tracking=True,physics_cpu_fallback=False,scope='Live NPU assembly and FP64 direction directly feed device-converted DD Jacobian and mass products; including contact, limit and mass terms for all52 candidates and native selection; selected-state finish and stopping included; full trajectory not yet included.');device=None;trace=None
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   from .generated_runtime import device_only
   from .mujoco_newton_fp64_active_runtime import DeviceNewtonFP64Linear
   from .mujoco_newton_raw_direction_runtime import DeviceRawNewtonDirection
   from .mujoco_dd_raw_matvec_runtime import Probe
   from .mujoco_dd_difference_matvec_runtime import Probe as Difference
   from .mujoco_dd_raw_dot_runtime import Probe as Dot
   from .mujoco_dd_gather_change_runtime import Probe as Gather
   from .mujoco_dd_reduce_runtime import Probe as Reduce
   from .mujoco_dd_contact_change_oracle import contact_change
   from .mujoco_dd_gather_limit_runtime import Probe as Limit
   from .mujoco_dd_gather_objective_runtime import Probe as Objective
   from .mujoco_dd_candidate_select_runtime import Select
   from .mujoco_dd_selected_finish_runtime import Finish
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=128*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   def upload(x):return tt.from_torch(torch.from_numpy(x.copy()),dtype=tt.float32,layout=tt.ROW_MAJOR_LAYOUT,device=device)
   batches=[[upload(v[f'input_{i}']) for i in range(7)]+[upload(v['free'])] for v in fixtures];slots=[tt.clone(x) for x in batches[0]]
   for batch in batches:
    for a,b in zip(batch,slots):tt.copy(a,b)
   linear=DeviceNewtonFP64Linear(device,16,r['metadata'][0]);direction=DeviceRawNewtonDirection(device,16)
   def zeros(rows):return tt.from_torch(torch.zeros((rows,64)),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device)
   matrices=[[zeros(rows),zeros(rows)] for rows in (3648,864)];products=[Probe(device,[*matrix,direction.raw]) for matrix in matrices]
   vectors=[upload(np.zeros((16,64),np.float32)) for _ in range(3)];differences=[Difference(device,[*matrices[0],vectors[0],vectors[2]]),Difference(device,[*matrices[1],vectors[0],vectors[1]])]
   mass_vectors=[[zeros(32),zeros(32)] for _ in range(2)];terms=[Dot(device,[*matrix,direction.raw]) for matrix in mass_vectors]
   gather_inputs=[upload(np.zeros((16,256),np.float32)) for _ in range(6)]+[upload(np.zeros((16,1024),np.float32))];gather=Gather(device,gather_inputs,r['metadata'][0]);reduce_inputs=[tt.empty((832,64),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for _ in range(2)];contact_reduce=Reduce(device,reduce_inputs)
   limit_gather=Limit(device,gather_inputs[:6]);limit_inputs=[tt.empty((832,64),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for _ in range(2)];limit_reduce=Reduce(device,limit_inputs);objective=Objective(device,[*contact_reduce.outputs,*limit_reduce.outputs,*terms[0].outputs,*terms[1].outputs]);selector=Select(device,objective.outputs)
   finish=Finish(device,16,r['metadata'])
   def run():
    linear(*slots[:7]);direction(*linear.outputs[:2])
    for index,matrix,product in zip((4,1),matrices,products):
     padded=tt.pad(slots[index],[(0,0),(0,0),(0,10)],0.);value=tt.to_layout(tt.reshape(padded,(matrix[0].shape[0],64)),tt.TILE_LAYOUT);tt.copy(value,matrix[0]);product(0)
    for index,dst in zip((0,7),vectors[:2]):tt.copy(tt.pad(slots[index],[(0,0),(0,10)],0.),dst)
    for product in differences:product(0)
    for product,matrix,term in zip((differences[1],products[1]),mass_vectors,terms):
     for src,dst in zip(product.outputs,matrix):
      value=tt.reshape(tt.to_layout(src,tt.ROW_MAJOR_LAYOUT),(16,54));value=tt.pad(value,[(0,16),(0,10)],0.);tt.copy(tt.to_layout(value,tt.TILE_LAYOUT),dst)
     term(0)
    for product,destinations in zip((differences[0],products[0]),(gather_inputs[:2],gather_inputs[2:4])):
     for src,dst in zip(product.outputs,destinations):tt.copy(tt.pad(tt.reshape(tt.to_layout(src,tt.ROW_MAJOR_LAYOUT),(16,228)),[(0,0),(0,28)],0.),dst)
    for index,dst in zip((6,5),gather_inputs[4:6]):tt.copy(tt.pad(slots[index],[(0,0),(0,28)],0.),dst)
    tt.copy(tt.reshape(tt.pad(slots[3],[(0,0),(0,0),(0,11)],0.),(16,1024)),gather_inputs[6]);gather(0)
    for src,dst in zip(gather.outputs,reduce_inputs):tt.copy(tt.reshape(src,(832,64)),dst)
    contact_reduce(0);limit_gather(0)
    for src,dst in zip(limit_gather.outputs,limit_inputs):tt.copy(tt.reshape(src,(832,64)),dst)
    limit_reduce(0);objective(0);selector();finish(slots[:7],slots[7],direction.raw,selector.output)
   with device_only(utils):
    finish.reset();run();tt.synchronize_device(device);finish.reset();trace=tt.begin_trace_capture(device,cq_id=0);run();tt.end_trace_capture(device,trace,cq_id=0)
   for row,v,batch in zip(r['records'],fixtures,batches):
    for a,b in zip(batch,slots):tt.copy(a,b)
    with device_only(utils):
     finish.reset();tt.synchronize_device(device);start=time.perf_counter();tt.execute_trace(device,trace,cq_id=0,blocking=True);elapsed=time.perf_counter()-start
    raw=tt.to_torch(direction.raw).numpy().copy().view('float64');assert np.all(raw[:,54]==54);np.testing.assert_allclose(raw[:,:54],v['direction'][:,:54],rtol=1e-8,atol=1e-7)
    errors={};saved={'direction':raw}
    for name,index,product in zip(('jacobian_direction','mass_direction','jacobian_acceleration','mass_difference'),(4,1,4,1),[*products,*differences]):
     hi,lo=[tt.to_torch(x).numpy().copy() for x in product.outputs];actual=(hi.astype('float64')+lo).reshape(16,-1);matrix=v[f'input_{index}'].astype(np.longdouble);vector=raw[:,:54].astype(np.longdouble) if name.endswith('direction') else v['input_0'].astype(np.longdouble)-(v['free'].astype(np.longdouble) if name=='mass_difference' else 0);expected=np.einsum('brj,bj->br',matrix,vector);scale=np.maximum(np.einsum('brj,bj->br',abs(matrix),abs(vector)),1);error=float(np.max(abs(actual-expected)/scale));assert error<5e-13 and np.isfinite(actual).all(),(name,error);errors[name]=dict(normalized=error,absolute=float(np.max(abs(actual-expected))));saved[name]=actual;saved[name+'_expected']=expected.astype('float64')
    for name,term,vector in zip(('linear','quadratic'),terms,(v['input_0'].astype(np.longdouble)-v['free'].astype(np.longdouble),raw[:,:54].astype(np.longdouble))):
     hi,lo=[tt.to_torch(x).numpy().copy() for x in term.outputs];actual=(hi.astype('float64')+lo)[:16,0];matrix=v['input_1'].astype(np.longdouble);direction_ld=raw[:,:54].astype(np.longdouble);expected=np.einsum('bi,bij,bj->b',direction_ld,matrix,vector);scale=np.maximum(np.einsum('bi,bij,bj->b',abs(direction_ld),abs(matrix),abs(vector)),1);error=float(np.max(abs(actual-expected)/scale));assert error<5e-13 and np.isfinite(actual).all(),(name,error);assert not np.count_nonzero(hi[16:]) and not np.count_nonzero(lo[16:]);errors[name]=dict(normalized=error,absolute=float(np.max(abs(actual-expected))));saved[name]=actual;saved[name+'_expected']=expected.astype('float64')
    hi,lo=[tt.to_torch(x).numpy().copy() for x in contact_reduce.outputs];actual=hi.astype('float64')+lo;jac=v['input_4'].astype(np.longdouble);ja=np.einsum('brj,bj->br',jac,v['input_0'].astype(np.longdouble));jd=np.einsum('brj,bj->br',jac,raw[:,:54].astype(np.longdouble));expected=contact_change(ja,jd,v['input_6'].astype(np.longdouble),v['input_5'].astype(np.longdouble),v['input_3'].astype(np.longdouble),r['metadata'][0]);error=float(np.max(abs(actual-expected)/np.maximum(abs(expected),1)));assert np.isfinite(actual).all() and error<1e-10,error;assert not np.count_nonzero(actual.reshape(52,16)[-1]);errors['contact_candidates']=dict(normalized=error,absolute=float(np.max(abs(actual-expected))));saved['contact_candidates']=actual;saved['contact_candidates_expected']=expected.astype('float64')
    contact_expected=expected.reshape(52,16);alpha=np.array([2.**-i for i in range(51)]+[0.],np.longdouble)[:,None,None];value=(ja-v['input_6'].astype(np.longdouble))[:,:36];delta=alpha*jd[:,:36];following=value+delta;before=np.minimum(value,0);after=np.minimum(following,0);change=np.where((value<0)&(following<0),delta,after-before);limit_expected=(.5*v['input_5'][:,:36].astype(np.longdouble)*change*(2*before+change)).sum(axis=2)
    dl=raw[:,:54].astype(np.longdouble);mass=v['input_1'].astype(np.longdouble);linear_expected=np.einsum('bi,bij,bj->b',dl,mass,v['input_0'].astype(np.longdouble)-v['free'].astype(np.longdouble));quadratic_expected=np.einsum('bi,bij,bj->b',dl,mass,dl);mass_expected=alpha[:,:,0]*linear_expected+.5*alpha[:,:,0]**2*quadratic_expected;whole_expected=contact_expected+limit_expected+mass_expected
    hi,lo=[tt.to_torch(x).numpy().copy() for x in objective.outputs];whole_actual=(hi.astype('float64')+lo).ravel()[:832].reshape(52,16);scale=np.maximum(abs(contact_expected)+abs(limit_expected)+abs(mass_expected),1);error=float(np.max(abs(whole_actual-whole_expected)/scale));assert np.isfinite(whole_actual).all() and error<1e-10,error
    selected=tt.to_torch(selector.output).numpy().copy();expected_index=np.argmin(whole_expected,axis=0);assert np.array_equal(selected[:,2].astype('int64'),expected_index) and not np.count_nonzero(selected[:,4]),(selected[:,2],expected_index)
    historical=source/f"native-affine-v1-{row['step']}-{row['state']}.npz"
    with np.load(historical) as z:assert np.array_equal(selected[:,2].astype('int64'),z['raw'][:,387].astype('int64'))
    hashes[str(historical)]=digest(historical);errors['objective']=dict(normalized=error,absolute=float(np.max(abs(whole_actual-whole_expected))));saved['objective']=whole_actual;saved['objective_expected']=whole_expected.astype('float64');saved['selected']=selected;saved['expected_index']=expected_index
    search_raw=tt.to_torch(finish.raw).numpy().copy().view('float64');search_flags=tt.to_torch(finish.flags).numpy().copy()
    with np.load(historical) as z:
     np.testing.assert_allclose(search_raw,z['raw'],rtol=1e-10,atol=1e-9);assert np.array_equal(search_flags,z['flags'])
    for key,actual_value in (('acceleration',search_raw[:,:54]),('force',search_raw[:,64:292]),('reaction',search_raw[:,320:374]),('cost',search_raw[:,384]),('norm',search_raw[:,385])):np.testing.assert_allclose(actual_value,v[key],rtol=1e-9,atol=1e-8)
    assert np.array_equal(search_raw[:,389].astype('bool'),v['done']);assert not np.count_nonzero(search_flags[:,1]);saved['search_raw']=search_raw;saved['search_flags']=search_flags
    p=folder/f"case-{row['step']}-{row['state']}.npz";np.savez_compressed(p,**saved);hashes[str(p)]=digest(p)
    for i,x in enumerate(slots):assert tt.to_torch(x).numpy().tobytes()==(v[f'input_{i}'] if i<7 else v['free']).tobytes()
    report['records'].append(dict(**row,errors=errors,diagnostic_seconds=elapsed));write_json(path,report)
   report.update(passed=True,state='checked',environments=160,replays=10,inputs_unchanged=True,live_direction_connected=True)
  except BaseException as error:report.update(state='failed',error=f'{type(error).__name__}: {error}');raise
  finally:
   if device is not None:
    if trace is not None:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
 print('DD_LIVE_DIRECTION_PASS',report['records'],flush=True)
if __name__=='__main__':main()
