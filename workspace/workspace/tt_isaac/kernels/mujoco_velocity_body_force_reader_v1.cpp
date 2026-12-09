#include "api/dataflow/dataflow_api.h"
void kernel_main(){
constexpr auto a0=TensorAccessorArgs<0>();const auto t0=TensorAccessor(a0,get_arg_val<uint32_t>(0));
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto t1=TensorAccessor(a1,get_arg_val<uint32_t>(1));
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();const auto t2=TensorAccessor(a2,get_arg_val<uint32_t>(2));
unsigned env=get_arg_val<uint32_t>(3);cb_reserve_back(30,3);unsigned base=get_write_ptr(30);
for(unsigned r=0;r<54;r++){noc_async_read_page(env*54+r,t0,base+0+r*64);}
for(unsigned r=0;r<54;r++){noc_async_read_page(env*54+r,t1,base+3456+r*64);}
for(unsigned r=0;r<54;r++){noc_async_read_page(env*54+r,t2,base+6912+r*64);}
noc_async_read_barrier();cb_reserve_back(0,22);auto* out=reinterpret_cast<uint32_t*>(get_write_ptr(0));
const auto* v0=reinterpret_cast<const uint32_t*>(base+0);
for(unsigned b=0;b<64;b++)for(unsigned k=0;k<10;k++){out[(0+k)*1024+b]=b<54?v0[b*16+k]:0;}
const auto* v1=reinterpret_cast<const uint32_t*>(base+3456);
for(unsigned b=0;b<64;b++)for(unsigned k=0;k<6;k++){out[(10+k)*1024+b]=b<54?v1[b*16+k]:0;}
const auto* v2=reinterpret_cast<const uint32_t*>(base+6912);
for(unsigned b=0;b<64;b++)for(unsigned k=0;k<6;k++){out[(16+k)*1024+b]=b<54?v2[b*16+k]:0;}
cb_push_back(0,22);cb_push_back(30,3);cb_pop_front(30,3);}
