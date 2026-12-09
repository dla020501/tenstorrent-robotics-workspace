#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto d=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto p=TensorAccessor(a1,get_arg_val<uint32_t>(1));const auto f=TensorAccessor(a2,get_arg_val<uint32_t>(2));const auto od=TensorAccessor(a3,get_arg_val<uint32_t>(3));const auto op=TensorAccessor(a4,get_arg_val<uint32_t>(4));const auto of=TensorAccessor(a5,get_arg_val<uint32_t>(5));const unsigned env=get_arg_val<uint32_t>(6),lane=get_arg_val<uint32_t>(7),lanes=get_arg_val<uint32_t>(8);
 const unsigned chunk=((12495+lanes*8-1)/(lanes*8))*8,start=lane*chunk,stop=(start+chunk<12496?start+chunk:12496);
 if(start>=12496)return;
 cb_reserve_back(0,4);const uint32_t base=get_write_ptr(0);auto* distances=reinterpret_cast<unsigned*>(base);auto* one=reinterpret_cast<unsigned*>(base+8192);auto* frame=reinterpret_cast<unsigned*>(base+8448);auto* outframe=reinterpret_cast<unsigned*>(base+8576);
 for(unsigned i=0;i<chunk;i++){distances[i]=0;}for(unsigned i=0;i<8;i++){outframe[i]=0;}
 for(unsigned i=start;i<stop && i<12495;i++){
  const unsigned row=env*12495+i;noc_async_read_page(row,d,base+8192);noc_async_read_page(row,p,base+8320);noc_async_read_page(row,f,base+8448);noc_async_read_barrier();distances[i-start]=one[0];
  noc_async_write_page(row,op,base+8320);noc_async_write_barrier();
  for(unsigned j=0;j<3;j++){for(unsigned k=0;k<3;k++){outframe[k]=frame[j*3+k];}noc_async_write_page(row*3+j,of,base+8576);noc_async_write_barrier();}
 }
 // FP32 [batch,12495] rows are padded to a 32-byte boundary (49984 bytes).
 // Bounded transfers avoid exceeding NoC burst limits for this wide row.
 for(unsigned off=0;off<(stop-start)*4;off+=1024){const unsigned size=((stop-start)*4-off)<1024?((stop-start)*4-off):1024;noc_async_write(base+off,get_noc_addr(env,od)+start*4+off,size);noc_async_write_barrier();}
 cb_push_back(0,4);cb_pop_front(0,4);
}
