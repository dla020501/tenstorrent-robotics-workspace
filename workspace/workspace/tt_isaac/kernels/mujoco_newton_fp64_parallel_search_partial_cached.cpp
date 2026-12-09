#include "api/dataflow/dataflow_api.h"
#include "mujoco_newton_fp64_parallel_search_v3.hpp"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
constexpr auto a6=TensorAccessorArgs<a5.next_compile_time_args_offset()>();
constexpr auto a7=TensorAccessorArgs<a6.next_compile_time_args_offset()>();
constexpr auto a8=TensorAccessorArgs<a7.next_compile_time_args_offset()>();
constexpr auto a9=TensorAccessorArgs<a8.next_compile_time_args_offset()>();
constexpr auto a10=TensorAccessorArgs<a9.next_compile_time_args_offset()>();
constexpr auto a11=TensorAccessorArgs<a10.next_compile_time_args_offset()>();
constexpr auto a12=TensorAccessorArgs<a11.next_compile_time_args_offset()>();
constexpr auto a13=TensorAccessorArgs<a12.next_compile_time_args_offset()>();
constexpr auto a14=TensorAccessorArgs<a13.next_compile_time_args_offset()>();
constexpr auto a15=TensorAccessorArgs<a14.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto acc=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 const auto mass=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const auto smooth=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 const auto friction=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const auto jac=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 const auto weight=TensorAccessor(a5,get_arg_val<uint32_t>(5));
 const auto target=TensorAccessor(a6,get_arg_val<uint32_t>(6));
 const auto free_acc=TensorAccessor(a7,get_arg_val<uint32_t>(7));
 const auto direction=TensorAccessor(a8,get_arg_val<uint32_t>(8));
 const auto meta=TensorAccessor(a9,get_arg_val<uint32_t>(9));
 const auto flagsout=TensorAccessor(a14,get_arg_val<uint32_t>(14));
 const auto partials=TensorAccessor(a15,get_arg_val<uint32_t>(15));
 const unsigned env=get_arg_val<uint32_t>(16),lane=get_arg_val<uint32_t>(17);cb_reserve_back(0,32);const uint32_t base=get_write_ptr(0);
 noc_async_read_page(env,flagsout,base+87552);noc_async_read_barrier();auto* flags=reinterpret_cast<uint32_t*>(base+87552);
 if(flags[0]){cb_push_back(0,32);cb_pop_front(0,32);return;}
 noc_async_read_page(env,acc,base);for(unsigned r=0;r<54;r++)noc_async_read_page(env*54+r,mass,base+256+r*256);
 noc_async_read_page(env,smooth,base+14080);for(unsigned r=0;r<64;r++)noc_async_read_page(env*64+r,friction,base+14336+r*64);
 for(unsigned r=0;r<228;r++)noc_async_read_page(env*228+r,jac,base+18432+r*256);
 noc_async_read_page(env,weight,base+76800);noc_async_read_page(env,target,base+77824);noc_async_read_page(0,meta,base+78848);noc_async_read_page(env,free_acc,base+78912);noc_async_read_page(env,direction,base+79360);noc_async_read_barrier();
 const auto* a=reinterpret_cast<const float*>(base);const auto* m=reinterpret_cast<const float*>(base+256);const auto* f=reinterpret_cast<const float*>(base+14336);const auto* j=reinterpret_cast<const float*>(base+18432);const auto* d=reinterpret_cast<const float*>(base+76800);const auto* t=reinterpret_cast<const float*>(base+77824);const auto* metadata=reinterpret_cast<const double*>(base+78848);const auto* free=reinterpret_cast<const float*>(base+78912);const auto* dir=reinterpret_cast<const double*>(base+79360);auto* raw=reinterpret_cast<double*>(base+81920);

 for(unsigned i=0;i<16;i++)raw[i]=0.;
 bool valid=dir[54]==54.;for(unsigned i=0;i<54;i++)valid=valid&&isfinite(dir[i]);
 if(valid)mujoco_newton_fp64_parallel_search::partial(a,dir,m,free,j,d,t,f,metadata,raw,reinterpret_cast<double*>(base+90112),lane,4);
 else raw[4]=1.;
 noc_async_write_page(env*4+lane,partials,base+81920);noc_async_write_barrier();
 cb_push_back(0,32);cb_pop_front(0,32);
}
