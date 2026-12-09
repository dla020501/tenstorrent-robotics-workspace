#include "api/dataflow/dataflow_api.h"
namespace {constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();}
void kernel_main(){
 const auto left=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto right=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const unsigned begin=get_arg_val<uint32_t>(2),end=get_arg_val<uint32_t>(3),m=get_arg_val<uint32_t>(5),n=get_arg_val<uint32_t>(6),k=get_arg_val<uint32_t>(7),tiles=get_arg_val<uint32_t>(8);
 const unsigned mt=(m+31)/32,nt=(n+31)/32,kt=(k+31)/32;
 for(unsigned block=begin;block<end;block++){
  const unsigned env=block/(m*nt),i=(block/nt)%m,j=block%nt;
  cb_reserve_back(0,tiles);cb_reserve_back(1,tiles);const uint32_t pa=get_write_ptr(0),pb=get_write_ptr(1);
  for(unsigned tile=0;tile<tiles;tile++){
   if(tile<kt){
    const uint64_t src=get_noc_addr((env*mt+i/32)*kt+tile,left);const unsigned row=i%32,offset=(row/16)*512+(row%16)*16;
    noc_async_read(src+offset*4,pa+tile*4096,64);noc_async_read(src+(offset+256)*4,pa+tile*4096+1024,64);
    noc_async_read_page((env*nt+j)*kt+tile,right,pb+tile*4096);
   }else{
    auto* a=reinterpret_cast<uint32_t*>(pa+tile*4096);auto* b=reinterpret_cast<uint32_t*>(pb+tile*4096);
    for(unsigned x=0;x<1024;x++){a[x]=0;b[x]=0;}
   }
  }
  noc_async_read_barrier();
  if(k%32){
   auto* a=reinterpret_cast<uint32_t*>(pa+(kt-1)*4096);auto* b=reinterpret_cast<uint32_t*>(pb+(kt-1)*4096);
   for(unsigned col=k%32;col<32;col++){
    a[(col/16)*256+col%16]=0;
    for(unsigned row=0;row<32;row++){b[(row/16)*512+(col/16)*256+(row%16)*16+col%16]=0;}
   }
  }
  cb_push_back(0,tiles);cb_push_back(1,tiles);
 }
}
