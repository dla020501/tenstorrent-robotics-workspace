#include "api/dataflow/dataflow_api.h"
void kernel_main(){
constexpr auto a0=TensorAccessorArgs<0>();const auto t0=TensorAccessor(a0,get_arg_val<uint32_t>(0));
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();const auto t1=TensorAccessor(a1,get_arg_val<uint32_t>(1));
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();const auto t2=TensorAccessor(a2,get_arg_val<uint32_t>(2));
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();const auto t3=TensorAccessor(a3,get_arg_val<uint32_t>(3));
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();const auto t4=TensorAccessor(a4,get_arg_val<uint32_t>(4));
unsigned env=get_arg_val<uint32_t>(5);cb_reserve_back(30,7);unsigned base=get_write_ptr(30);
for(unsigned r=0;r<54;r++){noc_async_read_page(env*54+r,t0,base+0+r*64);}
for(unsigned r=0;r<162;r++){noc_async_read_page(env*162+r,t1,base+3456+r*64);}
for(unsigned r=0;r<162;r++){noc_async_read_page(env*162+r,t2,base+13824+r*64);}
noc_async_read_page(env,t3,base+24192);
for(unsigned r=0;r<54;r++){noc_async_read_page(env*54+r,t4,base+24448+r*64);}
noc_async_read_barrier();
const auto* inertia=reinterpret_cast<const uint32_t*>(base+0);
const auto* rotation=reinterpret_cast<const uint32_t*>(base+3456);
const auto* skew=reinterpret_cast<const uint32_t*>(base+13824);
const auto* mass=reinterpret_cast<const uint32_t*>(base+24192);
const auto* offset=reinterpret_cast<const uint32_t*>(base+24448);
cb_reserve_back(0,26);auto* out=reinterpret_cast<uint32_t*>(get_write_ptr(0));
for(unsigned b=0;b<64;b++){
 for(unsigned k=0;k<3;k++){out[k*1024+b]=b<54?inertia[b*16+k]:0;out[(22+k)*1024+b]=b<54?offset[b*16+k]:0;}
 for(unsigned k=0;k<9;k++){out[(3+k)*1024+b]=b<54?rotation[(b*3+k/3)*16+k%3]:0;out[(12+k)*1024+b]=b<54?skew[(b*3+k/3)*16+k%3]:0;}
 out[21*1024+b]=b<54?mass[b]:0;out[25*1024+b]=0;
}
cb_push_back(0,26);cb_push_back(30,7);cb_pop_front(30,7);
}
