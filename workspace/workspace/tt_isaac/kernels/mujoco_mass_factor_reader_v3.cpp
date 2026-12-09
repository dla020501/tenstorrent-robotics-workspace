#include "api/dataflow/dataflow_api.h"
namespace {inline unsigned at(unsigned r,unsigned c){return (r/32*2+c/32)*1024+(r%32/16)*512+(c%32/16)*256+(r%16)*16+c%16;}}
void kernel_main(){
 constexpr auto a=TensorAccessorArgs<0>();const auto input=TensorAccessor(a,get_arg_val<uint32_t>(0));unsigned env=get_arg_val<uint32_t>(1);
 cb_reserve_back(30,9);unsigned scratch=get_write_ptr(30);auto* m=reinterpret_cast<volatile uint32_t*>(scratch);auto* ready=reinterpret_cast<volatile uint32_t*>(get_semaphore(0));
 for(unsigned t=0;t<4;t++){noc_async_read_page(env*4+t,input,scratch+t*4096);}noc_async_read_barrier();
 for(unsigned i=4096;i<9216;i++){m[i]=0;}cb_push_back(30,9);
 unsigned serial=0;
 for(unsigned pivot=0;pivot<54;pivot++){
  cb_reserve_back(0,3);unsigned dst=get_write_ptr(0);auto* out=reinterpret_cast<uint32_t*>(dst);unsigned diag=m[at(pivot,pivot)];
  for(unsigned i=0;i<64;i++){out[i]=m[at(i,pivot)];out[1024+i]=diag;}
  cb_push_back(0,3);noc_semaphore_wait(ready,++serial);
  if(pivot==53)break;
  for(unsigned tile=0;tile<4;tile++){
   cb_reserve_back(0,3);dst=get_write_ptr(0);out=reinterpret_cast<uint32_t*>(dst);
   noc_async_read(get_noc_addr(scratch+tile*4096),dst,4096);
   for(unsigned r=0;r<32;r++){unsigned i=r/16*512+r%16*16;out[1024+i]=m[8192+tile/2*32+r];}
   for(unsigned c=0;c<32;c++){unsigned i=c/16*256+c%16;out[2048+i]=m[8192+tile%2*32+c];}
   noc_async_read_barrier();cb_push_back(0,3);noc_semaphore_wait(ready,++serial);
  }
 }
}
