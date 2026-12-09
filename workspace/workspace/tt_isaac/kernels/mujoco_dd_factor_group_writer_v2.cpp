#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();const auto hi=TensorAccessor(a0,get_arg_val<uint32_t>(0));constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto lo=TensorAccessor(a1,get_arg_val<uint32_t>(1));const unsigned tile=get_arg_val<uint32_t>(2),lane=tile%4;
 const auto peer=[&](unsigned i,uint32_t address){return get_noc_addr(get_arg_val<uint32_t>(3+2*i),get_arg_val<uint32_t>(4+2*i),address);};
 cb_wait_front(30,9);const unsigned scratch=get_read_ptr(30);auto* local=reinterpret_cast<volatile uint32_t*>(scratch);
 for(unsigned pivot=0;pivot<54;pivot++){
  if(lane==0){
   cb_wait_front(31,1);cb_wait_front(29,2);const auto* column=reinterpret_cast<const volatile uint32_t*>(get_read_ptr(29));
   for(unsigned i=0;i<64;i++){local[8192+i]=column[i];local[8256+i]=column[1024+i];}asm volatile("fence rw,rw" ::: "memory");
   for(unsigned k=1;k<4;k++){noc_async_write(scratch+32768,peer(k,scratch+32768),512);}
   noc_async_write_barrier();cb_pop_front(29,2);cb_pop_front(31,1);
   for(unsigned k=0;k<4;k++)noc_semaphore_inc(peer(k,get_semaphore(1)),1);
  }
  cb_wait_front(31,1);cb_wait_front(28,2);const auto* result=reinterpret_cast<const volatile uint32_t*>(get_read_ptr(28));
  for(unsigned r=0;r<32;r++)for(unsigned c=0;c<32;c++){
   unsigned row=lane/2*32+r,col=lane%2*32+c,index=r/16*512+c/16*256+r%16*16+c%16;
   if(row>pivot&&col>pivot&&row>=col&&row<54&&col<54){local[lane*1024+index]=result[index];local[(4+lane)*1024+index]=result[1024+index];}
   else if(col==pivot&&row>=pivot&&row<54){local[lane*1024+index]=local[8192+row];local[(4+lane)*1024+index]=local[8256+row];}
  }
  asm volatile("fence rw,rw" ::: "memory");
  for(unsigned k=0;k<4;k++){if(k!=lane){noc_async_write(scratch+lane*4096,peer(k,scratch+lane*4096),4096);noc_async_write(scratch+(4+lane)*4096,peer(k,scratch+(4+lane)*4096),4096);}}
  noc_async_write_barrier();cb_pop_front(28,2);cb_pop_front(31,1);
  for(unsigned k=0;k<4;k++)noc_semaphore_inc(peer(k,get_semaphore(2)),1);
 }
 noc_async_write_page(tile,hi,scratch+lane*4096);noc_async_write_page(tile,lo,scratch+(4+lane)*4096);noc_async_write_barrier();cb_pop_front(30,9);
}
