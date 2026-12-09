#include "api/dataflow/dataflow_api.h"
namespace {inline unsigned at(unsigned r,unsigned c){return (r/32*2+c/32)*1024+(r%32/16)*512+(c%32/16)*256+(r%16)*16+c%16;}}
void kernel_main(){
 constexpr auto a=TensorAccessorArgs<0>();const auto output=TensorAccessor(a,get_arg_val<uint32_t>(0));unsigned env=get_arg_val<uint32_t>(1);
 cb_wait_front(30,9);unsigned scratch=get_read_ptr(30);auto* m=reinterpret_cast<volatile uint32_t*>(scratch);auto* ready=reinterpret_cast<volatile uint32_t*>(get_semaphore(0));unsigned serial=0;
 for(unsigned pivot=0;pivot<54;pivot++){
  cb_wait_front(1,1);auto* col=reinterpret_cast<const volatile uint32_t*>(get_read_ptr(1));
  for(unsigned r=0;r<64;r++){unsigned value=r>=pivot&&r<54?col[r]:0;m[8192+r]=value;if(r<54)m[4096+at(pivot,r)]=value;}
  asm volatile("fence rw,rw" ::: "memory");cb_pop_front(1,1);noc_semaphore_set(ready,++serial);
  if(pivot==53)break;
  for(unsigned tile=0;tile<4;tile++){
   cb_wait_front(1,1);noc_async_read(get_noc_addr(get_read_ptr(1)),scratch+tile*4096,4096);noc_async_read_barrier();cb_pop_front(1,1);noc_semaphore_set(ready,++serial);
  }
 }
 for(unsigned t=0;t<4;t++){noc_async_write_page(env*4+t,output,scratch+(4+t)*4096);}noc_async_write_barrier();cb_pop_front(30,9);
}
