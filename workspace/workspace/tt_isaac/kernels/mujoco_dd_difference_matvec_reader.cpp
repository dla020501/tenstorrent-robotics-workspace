#include "api/dataflow/dataflow_api.h"
void kernel_main(){
 constexpr auto a0=TensorAccessorArgs<0>();const auto t0=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto t1=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();const auto t2=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();const auto t3=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const unsigned block=get_arg_val<uint32_t>(4),rows_per_env=get_arg_val<uint32_t>(5),first=block*32/rows_per_env,last=(block*32+31)/rows_per_env;
 cb_reserve_back(0,2);for(unsigned tile=0;tile<2;tile++)noc_async_read_page(block*2+tile,t0,get_write_ptr(0)+tile*4096);
 cb_reserve_back(1,2);for(unsigned tile=0;tile<2;tile++)noc_async_read_page(block*2+tile,t1,get_write_ptr(1)+tile*4096);
 cb_reserve_back(4,2);cb_reserve_back(5,2);cb_reserve_back(6,2);cb_reserve_back(7,2);
 for(unsigned env=first;env<=last;env++){noc_async_read_page(env,t2,get_write_ptr(4)+env*256);noc_async_read_page(env,t3,get_write_ptr(7)+env*256);}
 noc_async_read_barrier();cb_push_back(0,2);cb_push_back(1,2);
 const auto* acc=reinterpret_cast<const float*>(get_write_ptr(4));const auto* free=reinterpret_cast<const float*>(get_write_ptr(7));auto* hi=reinterpret_cast<float*>(get_write_ptr(5));auto* lo=reinterpret_cast<float*>(get_write_ptr(6));
 for(unsigned env=first;env<=last;env++)for(unsigned col=0;col<64;col++){
  const double value=col<54?double(acc[env*64+col])-double(free[env*64+col]):0.;const float h=float(value);hi[env*64+col]=h;lo[env*64+col]=float(value-double(h));
 }
 cb_reserve_back(2,2);cb_reserve_back(3,2);
 for(unsigned part=0;part<2;part++){
  const auto* source=reinterpret_cast<const uint32_t*>(get_write_ptr(5+part));auto* target=reinterpret_cast<uint32_t*>(get_write_ptr(2+part));
  for(unsigned row=0;row<32;row++){
   const unsigned env=(block*32+row)/rows_per_env;
   for(unsigned tile=0;tile<2;tile++)for(unsigned col=0;col<32;col++){
    const unsigned dst=tile*1024+(row/16)*512+(col/16)*256+(row%16)*16+col%16;
    target[dst]=source[env*64+tile*32+col];
   }
  }
 }
 cb_push_back(2,2);cb_push_back(3,2);
}
