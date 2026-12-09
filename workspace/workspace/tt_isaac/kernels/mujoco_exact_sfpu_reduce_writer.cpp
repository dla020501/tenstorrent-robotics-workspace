#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 const auto output=TensorAccessor(TensorAccessorArgs<0>(),get_arg_val<uint32_t>(0));
 const unsigned begin=get_arg_val<uint32_t>(1),end=get_arg_val<uint32_t>(2);
 for(unsigned row=begin;row<end;row++){
  cb_wait_front(16,1);noc_async_write_page(row,output,get_read_ptr(16));noc_async_write_barrier();cb_pop_front(16,1);
 }
}
