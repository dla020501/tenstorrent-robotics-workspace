#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto d=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto p=TensorAccessor(a1,get_arg_val<uint32_t>(1));const auto f=TensorAccessor(a2,get_arg_val<uint32_t>(2));const auto od=TensorAccessor(a3,get_arg_val<uint32_t>(3));const auto op=TensorAccessor(a4,get_arg_val<uint32_t>(4));const auto of=TensorAccessor(a5,get_arg_val<uint32_t>(5));const unsigned env=get_arg_val<uint32_t>(6);
 cb_reserve_back(0,16);const uint32_t base=get_write_ptr(0);auto* distances=reinterpret_cast<unsigned*>(base);auto* one=reinterpret_cast<unsigned*>(base+51200);auto* frame=reinterpret_cast<unsigned*>(base+51456);auto* outframe=reinterpret_cast<unsigned*>(base+51584);
 for(unsigned i=0;i<12544;i++){distances[i]=0;}for(unsigned i=0;i<8;i++){outframe[i]=0;}
 for(unsigned i=0;i<12495;i++){
  const unsigned row=env*12495+i;noc_async_read_page(row,d,base+51200);noc_async_read_page(row,p,base+51328);noc_async_read_page(row,f,base+51456);noc_async_read_barrier();distances[i]=one[0];
  noc_async_write_page(row,op,base+51328);noc_async_write_barrier();
  for(unsigned j=0;j<3;j++){for(unsigned k=0;k<3;k++){outframe[k]=frame[j*3+k];}noc_async_write_page(row*3+j,of,base+51584);noc_async_write_barrier();}
 }
 // FP32 [batch,12495] rows are padded to a 32-byte boundary (49984 bytes).
 // Bounded transfers avoid exceeding NoC burst limits for this wide row.
 for(unsigned off=0;off<49984;off+=1024){const unsigned size=(49984-off)<1024?(49984-off):1024;noc_async_write(base+off,get_noc_addr(env,od)+off,size);noc_async_write_barrier();}
 cb_push_back(0,16);cb_pop_front(0,16);
}
