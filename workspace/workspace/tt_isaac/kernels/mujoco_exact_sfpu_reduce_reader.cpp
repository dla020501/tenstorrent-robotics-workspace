#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 const auto input=TensorAccessor(TensorAccessorArgs<0>(),get_arg_val<uint32_t>(0));
 const unsigned begin=get_arg_val<uint32_t>(1),end=get_arg_val<uint32_t>(2),width=get_arg_val<uint32_t>(3);
 for(unsigned row=begin;row<end;row++){
  cb_reserve_back(0,width);const uint32_t base=get_write_ptr(0);
  for(unsigned tile=0;tile<width;tile++)noc_async_read_page(row*width+tile,input,base+tile*4096);
  noc_async_read_barrier();cb_push_back(0,width);
 }
}
