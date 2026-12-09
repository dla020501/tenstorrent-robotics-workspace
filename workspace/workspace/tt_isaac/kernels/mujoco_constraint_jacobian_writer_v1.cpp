#include "api/dataflow/dataflow_api.h"
void kernel_main(){constexpr auto a=TensorAccessorArgs<0>();const auto out=TensorAccessor(a,get_arg_val<uint32_t>(0));unsigned core=get_arg_val<uint32_t>(1),env=core/4,lane=core%4;
for(unsigned tile=lane;tile<12;tile+=4){cb_wait_front(2,1);noc_async_write_page(env*12+tile,out,get_read_ptr(2));noc_async_write_barrier();cb_pop_front(2,1);}}
