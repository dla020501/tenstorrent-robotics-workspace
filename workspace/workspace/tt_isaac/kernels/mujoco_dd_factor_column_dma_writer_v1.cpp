#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();const auto hi=TensorAccessor(a0,get_arg_val<uint32_t>(0));constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto lo=TensorAccessor(a1,get_arg_val<uint32_t>(1));constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();const auto status=TensorAccessor(a2,get_arg_val<uint32_t>(2));const unsigned tile=get_arg_val<uint32_t>(3),lane=tile%4;
 const auto peer=[&](unsigned i,uint32_t address){return get_noc_addr(get_arg_val<uint32_t>(4+2*i),get_arg_val<uint32_t>(5+2*i),address);};
 cb_wait_front(30,16);const unsigned scratch=get_read_ptr(30);auto* local=reinterpret_cast<volatile uint32_t*>(scratch);
 unsigned rank=54;bool uncertain=false;
 if(lane!=1)for(unsigned pivot=0;pivot<54;pivot++){
  if(lane==0){
   cb_wait_front(31,1);cb_wait_front(29,2);const auto* column=reinterpret_cast<const volatile uint32_t*>(get_read_ptr(29));
   if(column[64])rank--;
   if(column[1088])uncertain=true;
   noc_async_read(get_noc_addr(get_read_ptr(29)),scratch+32768,256);noc_async_read(get_noc_addr(get_read_ptr(29)+4096),scratch+33024,256);noc_async_read_barrier();asm volatile("fence rw,rw" ::: "memory");
   for(unsigned k=2;k<4;k++){noc_async_write(scratch+32768,peer(k,scratch+32768),512);}
   noc_async_write_barrier();cb_pop_front(29,2);cb_pop_front(31,1);
   for(unsigned k=0;k<4;k++)if(k!=1)noc_semaphore_inc(peer(k,get_semaphore(1)),1);
  }
  noc_semaphore_wait_min(reinterpret_cast<volatile uint32_t*>(get_semaphore(1)),pivot+1);
  if(lane!=1&&(pivot<32||lane==3)){
  cb_wait_front(31,1);cb_wait_front(28,2);const auto* result=reinterpret_cast<const volatile uint32_t*>(get_read_ptr(28));
  const unsigned first_col=lane%2*32;
  for(unsigned r=0;r<32;r++){
   unsigned row=lane/2*32+r;if(row>=54)continue;
   unsigned begin=pivot+1>first_col?pivot+1:first_col,end=row<first_col+31?row:first_col+31;if(end>53)end=53;
   for(unsigned col=begin;col<=end;col++){
    unsigned c=col-first_col,index=r/16*512+c/16*256+r%16*16+c%16;
    local[lane*1024+index]=result[index];local[(4+lane)*1024+index]=result[1024+index];
   }
   if(pivot>=first_col&&pivot<first_col+32&&row>=pivot){unsigned c=pivot-first_col,index=r/16*512+c/16*256+r%16*16+c%16;local[lane*1024+index]=local[8192+row];local[(4+lane)*1024+index]=local[8256+row];}
  }
  asm volatile("fence rw,rw" ::: "memory");
  if(lane!=0){noc_async_write(scratch+lane*4096,peer(0,scratch+lane*4096),4096);noc_async_write(scratch+(4+lane)*4096,peer(0,scratch+(4+lane)*4096),4096);}
  noc_async_write_barrier();cb_pop_front(28,2);cb_pop_front(31,1);
  }
  for(unsigned k=0;k<4;k++)if(k!=1)noc_semaphore_inc(peer(k,get_semaphore(2)),1);
 }
 if(lane==0){bool finite=local[8320]!=0;for(unsigned i=0;i<8;i++)local[8320+i]=0;local[8320]=finite?rank:0;local[8321]=finite?1:0;local[8322]=uncertain?1:0;noc_async_write_page(tile/4,status,scratch+33280);}
 noc_async_write_page(tile,hi,scratch+lane*4096);noc_async_write_page(tile,lo,scratch+(4+lane)*4096);noc_async_write_barrier();cb_pop_front(30,16);
}
