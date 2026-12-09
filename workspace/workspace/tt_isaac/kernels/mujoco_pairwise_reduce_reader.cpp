#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto input=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 const auto output=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const unsigned begin=get_arg_val<uint32_t>(2),end=get_arg_val<uint32_t>(3),width=get_arg_val<uint32_t>(4);
 cb_reserve_back(0,1);const uint32_t base=get_write_ptr(0);
 auto* values=reinterpret_cast<float*>(base);
 auto* result=reinterpret_cast<float*>(base+4096);
 for(unsigned j=0;j<32;j++)result[j]=0.f;
 for(unsigned row=begin;row<end;row++){
  noc_async_read_page(row,input,base);noc_async_read_barrier();
  for(unsigned half=width/2;half;half/=2)
   for(unsigned i=0;i<half;i++)values[i]=values[i]+values[i+half];
  result[0]=values[0];noc_async_write_page(row,output,base+4096);noc_async_write_barrier();
 }
 cb_push_back(0,1);cb_pop_front(0,1);
}
