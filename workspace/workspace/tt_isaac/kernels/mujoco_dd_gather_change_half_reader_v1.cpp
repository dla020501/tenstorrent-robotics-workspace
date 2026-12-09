#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();const auto t0=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto t1=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();const auto t2=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();const auto t3=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();const auto t4=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();const auto t5=TensorAccessor(a5,get_arg_val<uint32_t>(5));
 constexpr auto a6=TensorAccessorArgs<a5.next_compile_time_args_offset()>();const auto t6=TensorAccessor(a6,get_arg_val<uint32_t>(6));
 const unsigned task=get_arg_val<uint32_t>(7),candidate=task/2,half=task%2,impratio_hi=get_arg_val<uint32_t>(8),impratio_lo=get_arg_val<uint32_t>(9);cb_reserve_back(30,40);const unsigned scratch=get_write_ptr(30);
 for(unsigned env=0;env<8;env++)noc_async_read_page(half*8+env,t0,scratch+0+env*1024);
 for(unsigned env=0;env<8;env++)noc_async_read_page(half*8+env,t1,scratch+16384+env*1024);
 for(unsigned env=0;env<8;env++)noc_async_read_page(half*8+env,t2,scratch+32768+env*1024);
 for(unsigned env=0;env<8;env++)noc_async_read_page(half*8+env,t3,scratch+49152+env*1024);
 for(unsigned env=0;env<8;env++)noc_async_read_page(half*8+env,t4,scratch+65536+env*1024);
 for(unsigned env=0;env<8;env++)noc_async_read_page(half*8+env,t5,scratch+81920+env*1024);
 for(unsigned env=0;env<8;env++)noc_async_read_page(half*8+env,t6,scratch+98304+env*4096);
 noc_async_read_barrier();cb_reserve_back(0,32);auto* out=reinterpret_cast<uint32_t*>(get_write_ptr(0));const auto* src=reinterpret_cast<const uint32_t*>(scratch);
 for(unsigned point=0;point<512;point++){
  unsigned env=point/64,contact=point%64,row=point/32,col=point%32,tile_index=(row/16)*512+(col/16)*256+(row%16)*16+col%16;
  for(unsigned field=0;field<16;field++){
   unsigned hi=0,lo=0;
   if(field<3){unsigned at=env*256+36+contact*3+field;hi=src[at];lo=src[4096+at];}
   else if(field<6){hi=src[16384+env*256+36+contact*3+field-3];}
   else if(field<9){unsigned at=env*256+36+contact*3+field-6;hi=src[8192+at];lo=src[12288+at];}
   else if(field<12){hi=src[20480+env*256+36+contact*3+field-9];}
   else if(field<14){hi=src[24576+env*1024+contact*16+field-12];}
   else if(field==14){hi=impratio_hi;lo=impratio_lo;}
   else{hi=candidate==51?0u:(127u-candidate)<<23;}
   out[field*2048+tile_index]=hi;out[field*2048+1024+tile_index]=lo;out[field*2048+512+tile_index]=hi;out[field*2048+1536+tile_index]=lo;
  }
 }
 cb_push_back(0,32);
}
