#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
 constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
 const auto hi=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto lo=TensorAccessor(a1,get_arg_val<uint32_t>(1));const auto status=TensorAccessor(a2,get_arg_val<uint32_t>(2));const auto output=TensorAccessor(a3,get_arg_val<uint32_t>(3));unsigned env=get_arg_val<uint32_t>(4);
 cb_reserve_back(0,1);unsigned base=get_write_ptr(0);noc_async_read_page(env,hi,base);noc_async_read_page(env,lo,base+256);noc_async_read_page(env,status,base+1024);noc_async_read_barrier();const auto* h=reinterpret_cast<const float*>(base);const auto* l=reinterpret_cast<const float*>(base+256);auto* raw=reinterpret_cast<double*>(base+512);
 unsigned rank=*reinterpret_cast<const uint32_t*>(base+1024);union D{uint64_t u;double d;}nan;nan.u=0x7ff8000000000000ull;
 for(unsigned i=0;i<64;i++){raw[i]=i<54?(rank==54?double(h[i])+double(l[i]):nan.d):0.;}
 raw[54]=double(rank);
 noc_async_write_page(env,output,base+512);noc_async_write_barrier();cb_push_back(0,1);cb_pop_front(0,1);
}
