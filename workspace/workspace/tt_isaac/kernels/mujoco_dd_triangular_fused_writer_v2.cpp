#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();
 const auto t0=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
 const auto t1=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 cb_wait_front(30,130);const uint32_t scratch=get_read_ptr(30);auto* target=reinterpret_cast<volatile uint32_t*>(scratch+128*4096);auto* ready=reinterpret_cast<volatile uint32_t*>(get_semaphore(0));
 for(unsigned step=0;step<108;step++){
  cb_wait_front(31,1);cb_wait_front(29,2);const auto* source=reinterpret_cast<const volatile uint32_t*>(get_read_ptr(29));
  for(unsigned k=0;k<2048;k++)target[k]=source[k];
  asm volatile("fence rw,rw" ::: "memory");
  cb_pop_front(29,2);cb_pop_front(31,1);noc_semaphore_set(ready,step+1);
 }
 noc_async_write_page(0,t0,scratch+128*4096);noc_async_write_page(0,t1,scratch+129*4096);noc_async_write_barrier();cb_pop_front(30,130);
}
