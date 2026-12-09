#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto friction=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 const auto mapping=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const auto status=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 const auto out=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const auto result_status=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 const unsigned env=get_arg_val<uint32_t>(5);
 cb_reserve_back(0,4);const uint32_t base=get_write_ptr(0);
 noc_async_read_page(env,mapping,base);noc_async_read_page(env,status,base+256);noc_async_read_barrier();
 const auto* ids=reinterpret_cast<const uint32_t*>(base);
 const auto* stats=reinterpret_cast<const uint32_t*>(base+256);
 unsigned bad=stats[0] || stats[1]>64;
 for(unsigned i=0;i<stats[1] && i<64;i++)bad|=ids[i]>=12495 || (i && ids[i]<=ids[i-1]);
 auto* check=reinterpret_cast<uint32_t*>(base+768);
 for(unsigned k=0;k<8;k++){check[k]=0;}
 check[0]=bad;check[1]=stats[1];
 auto* row=reinterpret_cast<uint32_t*>(base+512);
 for(unsigned i=0;i<64;i++){
  for(unsigned k=0;k<8;k++)row[k]=bad?0x7fc00000u:0x3f800000u;
  if(!bad && i<stats[1] && ids[i]<12495){noc_async_read_page(ids[i],friction,base+512);noc_async_read_barrier();}
  noc_async_write_page(env*64+i,out,base+512);noc_async_write_barrier();
 }
 noc_async_write_page(env,result_status,base+768);noc_async_write_barrier();
 cb_push_back(0,4);cb_pop_front(0,4);
}
