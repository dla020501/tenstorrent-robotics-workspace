#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();const auto t0=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto t1=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();const auto t2=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();const auto t3=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();const auto t4=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();const auto t5=TensorAccessor(a5,get_arg_val<uint32_t>(5));
 constexpr auto a6=TensorAccessorArgs<a5.next_compile_time_args_offset()>();const auto t6=TensorAccessor(a6,get_arg_val<uint32_t>(6));
 constexpr auto a7=TensorAccessorArgs<a6.next_compile_time_args_offset()>();const auto t7=TensorAccessor(a7,get_arg_val<uint32_t>(7));
 cb_reserve_back(30,108);const unsigned scratch=get_write_ptr(30);
 for(unsigned tile=0;tile<26;tile++)noc_async_read_page(tile,t0,scratch+0+tile*4096);
 for(unsigned tile=0;tile<26;tile++)noc_async_read_page(tile,t1,scratch+106496+tile*4096);
 for(unsigned tile=0;tile<26;tile++)noc_async_read_page(tile,t2,scratch+212992+tile*4096);
 for(unsigned tile=0;tile<26;tile++)noc_async_read_page(tile,t3,scratch+319488+tile*4096);
 noc_async_read_page(0,t4,scratch+425984);
 noc_async_read_page(0,t5,scratch+430080);
 noc_async_read_page(0,t6,scratch+434176);
 noc_async_read_page(0,t7,scratch+438272);
 noc_async_read_barrier();cb_reserve_back(0,10);auto* out=reinterpret_cast<uint32_t*>(get_write_ptr(0));const auto* src=reinterpret_cast<const uint32_t*>(scratch);
 for(unsigned point=0;point<1024;point++){
  unsigned row=point/32,col=point%32,index=(row/16)*512+(col/16)*256+(row%16)*16+col%16;
  for(unsigned field=0;field<5;field++){
   unsigned hi=0,lo=0;
   if(point<832){
    unsigned env=point%16,candidate=point/16;
    if(field<2){unsigned at=point/32*1024+(point%32/16)*512+(point%16)*16;hi=src[field*52*1024+at];lo=src[(field*52+26)*1024+at];}
    else if(field<4){unsigned at=(104+(field-2)*2)*1024+env*16;hi=src[at];lo=src[at+1024];}
    else{hi=candidate==51?0u:(127u-candidate)<<23;}
   }
   out[field*2048+index]=hi;out[field*2048+1024+index]=lo;
  }
 }
 cb_push_back(0,10);
}
