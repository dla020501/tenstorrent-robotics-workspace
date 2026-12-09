#include "api/dataflow/dataflow_api.h"
void kernel_main(){constexpr auto a=TensorAccessorArgs<0>();const auto out=TensorAccessor(a,get_arg_val<uint32_t>(0));cb_wait_front(2,1);noc_async_write_page(0,out,get_read_ptr(2));noc_async_write_barrier();cb_pop_front(2,1);}
