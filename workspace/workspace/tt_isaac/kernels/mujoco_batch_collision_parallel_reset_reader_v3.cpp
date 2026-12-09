#include "api/dataflow/dataflow_api.h"
namespace { constexpr auto a0=TensorAccessorArgs<0>(); constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>(); constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>(); constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>(); }
void kernel_main(){
 const auto dist=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto pos=TensorAccessor(a1,get_arg_val<uint32_t>(1));const auto frame=TensorAccessor(a2,get_arg_val<uint32_t>(2));const auto status=TensorAccessor(a3,get_arg_val<uint32_t>(3));const unsigned env=get_arg_val<uint32_t>(4),lane=get_arg_val<uint32_t>(5),lanes=get_arg_val<uint32_t>(6);
 cb_reserve_back(0,1);const uint32_t base=get_write_ptr(0);auto* d=reinterpret_cast<float*>(base);auto* p=reinterpret_cast<float*>(base+128);auto* f=reinterpret_cast<float*>(base+256);auto* s=reinterpret_cast<unsigned*>(base+384);
 for(unsigned i=0;i<8;i++){d[i]=0.f;p[i]=0.f;s[i]=0;}d[0]=1.f;for(unsigned i=0;i<16;i++)f[i]=(i<9 && i%4==0)?1.f:0.f;
 for(unsigned i=lane;i<12495;i+=lanes){const unsigned row=env*12495+i;noc_async_write_page(row,dist,base);noc_async_write_page(row,pos,base+128);noc_async_write_page(row,frame,base+256);if((i/lanes)%32==31)noc_async_write_barrier();}
 if(lane==0){noc_async_write_page(env,status,base+384);}noc_async_write_barrier();cb_push_back(0,1);cb_pop_front(0,1);
}
