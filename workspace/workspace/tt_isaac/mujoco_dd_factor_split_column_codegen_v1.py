"""Emit a single SFPU kernel; each live DD value occupies a two-tile CB."""
from pathlib import Path
import numpy as np
from .mujoco_dd_factor_split_column_graph_v1 import build
ROOT=Path(__file__).parent

def generate():
 g,outputs=build();steps,output_slots,peak=g.schedule(outputs);nin=len(g.inputs);cb=lambda slot:slot-nin+1;output_slots=[cb(slot) for slot in output_slots]
 base=(ROOT/'kernels/mujoco_dd_fused_compute_v2.cpp').read_text();base=base[:base.index('inline void load_four')]
 base+='''
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template<unsigned operation> inline void contact_step(){
 for(unsigned i=0;i<8;i++){
  if constexpr(operation==8){
   sfpi::vFloat a=sfpi::dst_reg[i],b=sfpi::dst_reg[64+i],result=0.f;
   v_if(a<b){result=1.f;}v_elseif(a==b){sfpi::vFloat al=sfpi::dst_reg[32+i],bl=sfpi::dst_reg[96+i];v_if(al<bl){result=1.f;}v_endif;}v_endif;
   sfpi::dst_reg[i]=result;sfpi::dst_reg[32+i]=0.f;
  }
  if constexpr(operation==9){
   sfpi::vFloat c=sfpi::dst_reg[128+i],h=sfpi::dst_reg[64+i],l=sfpi::dst_reg[96+i];
   v_if(c!=0.f){h=sfpi::dst_reg[i];l=sfpi::dst_reg[32+i];}v_endif;
   sfpi::dst_reg[i]=h;sfpi::dst_reg[32+i]=l;
  }
'''
 constants={}
 for op,args,value in g.nodes:
  if op=='const' and value not in constants:constants[value]=10+len(constants)
 for value,op in constants.items():
  hi=np.float32(value);lo=np.float32(value-float(hi));base+=f'  if constexpr(operation=={op}){{sfpi::dst_reg[i]={float(hi):.18e}f;sfpi::dst_reg[32+i]={float(lo):.18e}f;}}\n'
 base+=''' }
}
}
#endif
inline void load_pair(unsigned cb,unsigned dst){cb_wait_front(cb,2);copy_init(cb);copy_tile(cb,0,dst);copy_tile(cb,1,dst+1);}
inline void save_pair(unsigned cb){tile_regs_commit();tile_regs_wait();cb_reserve_back(cb,2);pack_tile(0,cb);pack_tile(1,cb);cb_push_back(cb,2);tile_regs_release();}
void kernel_main(){compute_kernel_hw_startup(0,0);copy_init(0);add_binary_tile_init();
'''
 opcodes={'add':1,'sub':5,'mul':2,'divseed':3,'sqrtseed':4,'lt':8,'select':9}
 for i,slot,args,dead in steps:
  op,_,value=g.nodes[i]
  if op=='input':continue
  base+=f' // node {i}: {op}\n tile_regs_acquire();\n'
  order=[args[1],args[2],args[0]] if op=='select' else args
  for j,arg in enumerate(order):
   if arg<nin:base+=f' cb_wait_front(0,{2*nin});copy_init(0);copy_tile(0,{arg*2},{j*2});copy_tile(0,{arg*2+1},{j*2+1});\n'
   else:base+=f' load_pair({cb(arg)},{j*2});\n' 
  code=constants[value] if op=='const' else opcodes[op];fn='dd_step' if code<=5 else 'contact_step'
  base+=f' MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,{fn}<{code}>,0,VectorMode::RC));\n save_pair({cb(slot)});\n'
  for dead_slot in dead:
   if dead_slot>=nin:base+=f' cb_pop_front({cb(dead_slot)},2);\n'
 base+=f' cb_pop_front(0,{2*nin});cb_reserve_back(31,1);cb_push_back(31,1);\n}}\n'
 (ROOT/'kernels/mujoco_dd_factor_split_column_compute_v1.cpp').write_text(base)
 def accessors(n):
  return ''.join(f' constexpr auto a{i}=TensorAccessorArgs<{0 if i==0 else f"a{i-1}.next_compile_time_args_offset()"}>();\n const auto t{i}=TensorAccessor(a{i},get_arg_val<uint32_t>({i}));\n' for i in range(n))
 reader='#include "api/dataflow/dataflow_api.h"\nvoid kernel_main(){\n'+accessors(2*nin)+f' const unsigned tile=get_arg_val<uint32_t>({2*nin});cb_reserve_back(0,{2*nin});\n'
 for i in range(2*nin):reader+=f' noc_async_read_page(tile,t{i},get_write_ptr(0)+{i*4096});\n'
 reader+=f' noc_async_read_barrier();cb_push_back(0,{2*nin});\n}}\n'
 (ROOT/'kernels/mujoco_dd_factor_split_column_reader_v1.cpp').write_text(reader)
 writer='#include "api/dataflow/dataflow_api.h"\nvoid kernel_main(){\n'+accessors(2*len(outputs))+f' const unsigned tile=get_arg_val<uint32_t>({2*len(outputs)});cb_wait_front(31,1);\n'
 for i,slot in enumerate(output_slots):writer+=f' cb_wait_front({slot},2);noc_async_write_page(tile,t{i*2},get_read_ptr({slot}));noc_async_write_page(tile,t{i*2+1},get_read_ptr({slot})+4096);\n'
 writer+=' noc_async_write_barrier();\n'+''.join(f' cb_pop_front({slot},2);\n' for slot in output_slots)+' cb_pop_front(31,1);\n}\n'
 (ROOT/'kernels/mujoco_dd_factor_split_column_writer_v1.cpp').write_text(writer)
 return dict(nodes=len(g.nodes),peak=peak,output_slots=output_slots)
if __name__=='__main__':print(generate())
