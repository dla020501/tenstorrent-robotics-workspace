#include "api/dataflow/dataflow_api.h"
namespace {constexpr auto a0=TensorAccessorArgs<0>();constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();}
void kernel_main(){
 const auto left=TensorAccessor(a0,get_arg_val<uint32_t>(0));const auto right=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const unsigned begin=get_arg_val<uint32_t>(2),end=get_arg_val<uint32_t>(3),batch=get_arg_val<uint32_t>(4),m=get_arg_val<uint32_t>(5),n=get_arg_val<uint32_t>(6),k=get_arg_val<uint32_t>(7),tiles=get_arg_val<uint32_t>(8);
 cb_reserve_back(2,1);const uint32_t scratch=get_write_ptr(2);const auto* a=reinterpret_cast<const uint32_t*>(scratch);const auto* b=reinterpret_cast<const uint32_t*>(scratch+1024);
 for(unsigned block=begin;block<end;block++){
  cb_reserve_back(0,tiles);cb_reserve_back(1,tiles);auto* oa=reinterpret_cast<uint32_t*>(get_write_ptr(0));auto* ob=reinterpret_cast<uint32_t*>(get_write_ptr(1));
  for(unsigned row=0;row<32;row++){
   const unsigned index=block*32+row;const bool valid=index<batch*m*n;
   if(valid){const unsigned env=index/(m*n),i=(index%(m*n))/n,j=index%n;noc_async_read_page(env*m+i,left,scratch);noc_async_read_page(env*n+j,right,scratch+1024);noc_async_read_barrier();}
   for(unsigned col=0;col<tiles*32;col++){
    const unsigned local=col%32,offset=(col/32)*1024+(row/16)*512+(local/16)*256+(row%16)*16+local%16;
    oa[offset]=(valid&&col<k)?a[col]:0;ob[offset]=(valid&&col<k)?b[col]:0;
   }
  }
  cb_push_back(0,tiles);cb_push_back(1,tiles);
 }
 cb_push_back(2,1);cb_pop_front(2,1);
}
