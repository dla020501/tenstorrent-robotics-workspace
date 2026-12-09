#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto state=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 const auto output=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const unsigned env=get_arg_val<uint32_t>(2);
 cb_reserve_back(0,1);const uint32_t base=get_write_ptr(0);
 noc_async_read_page(env,state,base);noc_async_read_barrier();
 const auto* input=reinterpret_cast<const double*>(base);
 auto* out=reinterpret_cast<float*>(base+1024);
 for(unsigned i=0;i<64;i++)out[i]=i<54?float(input[57+i]):0.f;
 noc_async_write_page(env,output,base+1024);noc_async_write_barrier();
 cb_push_back(0,1);cb_pop_front(0,1);
}
