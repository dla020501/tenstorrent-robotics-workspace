#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto gp=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto rp=TensorAccessor(a1,get_arg_val<uint32_t>(1));const auto go=TensorAccessor(a2,get_arg_val<uint32_t>(2));const auto ro=TensorAccessor(a3,get_arg_val<uint32_t>(3));const unsigned env=get_arg_val<uint32_t>(4),lanes=get_arg_val<uint32_t>(5);
 cb_reserve_back(0,1);const uint32_t base=get_write_ptr(0);
 for(unsigned k=0;k<lanes;k++){noc_async_read_page(env*lanes+k,gp,base+k*512);noc_async_read_page(env*lanes+k,rp,base+2048+k*512);}noc_async_read_barrier();
 const auto* g=reinterpret_cast<const uint32_t*>(base);const auto* r=reinterpret_cast<const uint32_t*>(base+2048);auto* outg=reinterpret_cast<uint32_t*>(base+4096);auto* outr=reinterpret_cast<uint32_t*>(base+4608);
 for(unsigned k=0;k<128;k++){unsigned i=k/2;outg[k]=i<54?g[(i%lanes)*128+k]:0;outr[k]=i<54?r[(i%lanes)*128+k]:0;}
 noc_async_write_page(env,go,base+4096);noc_async_write_page(env,ro,base+4608);noc_async_write_barrier();cb_push_back(0,1);cb_pop_front(0,1);
}
