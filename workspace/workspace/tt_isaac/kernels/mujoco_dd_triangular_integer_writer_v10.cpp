#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 const unsigned env=get_arg_val<uint32_t>(2);
 constexpr auto a0=TensorAccessorArgs<0>();
 const auto t0=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
 const auto t1=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 cb_wait_front(30,10);const uint32_t scratch=get_read_ptr(30);auto* target=reinterpret_cast<volatile uint32_t*>(scratch+8*4096);auto* ready=reinterpret_cast<volatile uint32_t*>(get_semaphore(0));
 for(unsigned step=0;step<108;step++){
  cb_wait_front(31,1);cb_wait_front(29,2);const auto* source=reinterpret_cast<const volatile uint32_t*>(get_read_ptr(29));
  const auto* quotient=reinterpret_cast<const volatile uint32_t*>(get_read_ptr(29));const bool back=step>=54;const unsigned pivot=back?107-step:step;
  target[pivot]=quotient[64+pivot];target[64+pivot]=quotient[1088+pivot];
  const unsigned begin=back?0:pivot+1,end=back?pivot:54;
  if(begin<end){
   const unsigned input=get_read_ptr(29),output=scratch+8*4096,bytes=(end-begin)*4;
   noc_async_read(get_noc_addr(input+begin*4),output+begin*4,bytes);
   noc_async_read(get_noc_addr(input+4096+begin*4),output+256+begin*4,bytes);
   noc_async_read_barrier();
  }
  asm volatile("fence rw,rw" ::: "memory");
  cb_pop_front(29,2);cb_pop_front(31,1);noc_semaphore_set(ready,step+1);
 }
 noc_async_write_page(env,t0,scratch+8*4096);noc_async_write_page(env,t1,scratch+8*4096+256);noc_async_write_barrier();cb_pop_front(30,10);
}
