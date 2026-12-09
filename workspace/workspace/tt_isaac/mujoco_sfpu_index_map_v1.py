"""Measure actual DST-register to tiled tensor mapping; diagnostic only."""
import os,fcntl,sys
from pathlib import Path
import numpy as np
from .storage import ROOT,DATA,device_lock_path,write_json,now
from .decplm_parameter_world import digest

def main():
 os.environ['TT_METAL_TRACE_ALLOC_TRACKING']='1';folder=DATA/'decplm/mujoco-adaptive/sfpu-index-map-v1';folder.mkdir(exist_ok=True);path=folder/'native.json';assert not path.exists()
 reader=folder/'reader.cpp';reader.write_text('''#include "api/dataflow/dataflow_api.h"
void kernel_main(){constexpr auto a0=TensorAccessorArgs<0>();const auto a=TensorAccessor(a0,get_arg_val<uint32_t>(0));constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto b=TensorAccessor(a1,get_arg_val<uint32_t>(1));cb_reserve_back(0,2);const auto p=get_write_ptr(0);noc_async_read_page(0,a,p);noc_async_read_page(0,b,p+4096);noc_async_read_barrier();cb_push_back(0,2);}
''')
 writer=folder/'writer.cpp';writer.write_text('''#include "api/dataflow/dataflow_api.h"
void kernel_main(){constexpr auto a0=TensorAccessorArgs<0>();const auto a=TensorAccessor(a0,get_arg_val<uint32_t>(0));constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto b=TensorAccessor(a1,get_arg_val<uint32_t>(1));cb_wait_front(16,2);const auto p=get_read_ptr(16);noc_async_write_page(0,a,p);noc_async_write_page(0,b,p+4096);noc_async_write_barrier();cb_pop_front(16,2);}
''')
 compute=folder/'compute.cpp';compute.write_text('''#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {inline void mapping(){for(unsigned i=0;i<32;i++){sfpi::dst_reg[i]=float(i+1);sfpi::dst_reg[32+i]=float(i+101);}}}
#endif
void kernel_main(){compute_kernel_hw_startup(0,16);copy_init(0);add_binary_tile_init();cb_wait_front(0,2);tile_regs_acquire();copy_tile(0,0,0);copy_tile(0,1,1);MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,mapping,0,VectorMode::RC_custom));tile_regs_commit();tile_regs_wait();cb_reserve_back(16,2);pack_tile(0,16);pack_tile(1,16);cb_push_back(16,2);tile_regs_release();cb_pop_front(0,2);}
''')
 hashes={str(p):digest(p) for p in (Path(__file__),reader,writer,compute)};report=dict(passed=False,sources_sha256=hashes);device=None;trace=None
 with device_lock_path().open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   import torch,ttnn as tt
   from .generated_runtime import device_only
   from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING
   assert TRACE_ALLOC_TRACKING;torch.set_num_threads(1);sys.path.insert(0,str(DATA/'decplm/pipeline/kinematics/graph_0'));import utils
   device=tt.open_mesh_device(mesh_shape=tt.MeshShape(1,1),l1_small_size=32768,trace_region_size=32*1024*1024);utils.DeviceGetter._instance=device;utils.DeviceGetter._mesh_shape=(1,1);utils.DeviceGetter._fabric_config=tt.FabricConfig.DISABLED
   inputs=[tt.from_torch(torch.zeros((32,32)),dtype=tt.float32,layout=tt.TILE_LAYOUT,device=device) for _ in range(2)];outputs=[tt.empty_like(t) for t in inputs];core=tt.CoreCoord(0,0);cores=tt.CoreRangeSet([tt.CoreRange(core,core)]);ra,wa=tt.RuntimeArgs(),tt.RuntimeArgs();ra[0][0]=[t.buffer_address() for t in inputs];wa[0][0]=[t.buffer_address() for t in outputs]
   cfg=tt.ComputeConfigDescriptor(fp32_dest_acc_en=True,math_approx_mode=False,dst_full_sync_en=True);cfg.unpack_to_dest_mode=[tt.UnpackToDestMode.UnpackToDestFp32 if i<32 else tt.UnpackToDestMode.Default for i in range(64)];access=lambda ts:[v for t in ts for v in tt.TensorAccessorArgs(t).get_compile_time_args()]
   kernels=[tt.KernelDescriptor(kernel_source=str(reader),core_ranges=cores,compile_time_args=access(inputs),runtime_args=ra,config=tt.ReaderConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(writer),core_ranges=cores,compile_time_args=access(outputs),runtime_args=wa,config=tt.WriterConfigDescriptor()),tt.KernelDescriptor(kernel_source=str(compute),core_ranges=cores,config=cfg)];cbs=[tt.CBDescriptor(total_size=8192,core_ranges=cores,format_descriptors=[tt.CBFormatDescriptor(buffer_index=i,data_format=tt.float32,page_size=4096)]) for i in (0,16)]
   def run():tt.generic_op([*inputs,*outputs],tt.ProgramDescriptor(kernels=kernels,cbs=cbs,semaphores=[]))
   with device_only(utils):run();tt.synchronize_device(device);trace=tt.begin_trace_capture(device,cq_id=0);run();tt.end_trace_capture(device,trace,cq_id=0);tt.execute_trace(device,trace,cq_id=0,blocking=True)
   arrays=[tt.to_torch(t).numpy().copy() for t in outputs];p=folder/'mapping.npz';np.savez_compressed(p,first=arrays[0],second=arrays[1]);hashes[str(p)]=digest(p);assert all(np.all(np.isfinite(x)) for x in arrays);report.update(passed=True,mapping_first=arrays[0].astype(int).tolist(),mapping_second=arrays[1].astype(int).tolist(),scope='Observed DST register mapping only, not physics or speed proof.')
   print('SFPU_MAPPING_PASS',arrays[0][:6,:],flush=True)
  finally:
   if device is not None:
    if trace is not None:tt.release_trace(device,trace)
    tt.close_mesh_device(device)
   write_json(path,{**report,'checked_at':now()})
if __name__=='__main__':main()
