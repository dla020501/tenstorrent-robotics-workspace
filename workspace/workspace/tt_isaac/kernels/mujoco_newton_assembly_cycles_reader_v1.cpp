#include "api/dataflow/dataflow_api.h"
#include "mujoco_newton_fp64_zero_product_v2.hpp"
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
}
void kernel_main(){
 const auto acc=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 const auto mass=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const auto smooth=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 const auto friction=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const auto jac=TensorAccessor(a4,get_arg_val<uint32_t>(4));
 const auto weight=TensorAccessor(a5,get_arg_val<uint32_t>(5));
 const auto target=TensorAccessor(a6,get_arg_val<uint32_t>(6));
 const auto meta=TensorAccessor(a7,get_arg_val<uint32_t>(7));
 const auto matrix_out=TensorAccessor(a8,get_arg_val<uint32_t>(8));
 const auto gradient_out=TensorAccessor(a9,get_arg_val<uint32_t>(9));
 const auto force_out=TensorAccessor(a10,get_arg_val<uint32_t>(10));
 const auto reaction_out=TensorAccessor(a11,get_arg_val<uint32_t>(11));
 const unsigned env=get_arg_val<uint32_t>(12),lane=get_arg_val<uint32_t>(13),lanes=get_arg_val<uint32_t>(14);
 cb_reserve_back(0,48);const uint32_t base=get_write_ptr(0);
 const uint32_t tick0=reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
 noc_async_read_page(env,acc,base);
 for(unsigned r=0;r<54;r++)noc_async_read_page(env*54+r,mass,base+256+r*256);
 noc_async_read_page(env,smooth,base+14080);
 for(unsigned r=0;r<64;r++)noc_async_read_page(env*64+r,friction,base+14336+r*64);
 for(unsigned r=0;r<228;r++)noc_async_read_page(env*228+r,jac,base+18432+r*256);
 noc_async_read_page(env,weight,base+76800);noc_async_read_page(env,target,base+77824);noc_async_read_page(0,meta,base+78848);noc_async_read_barrier();
 const uint32_t tick1=reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
 const float* a=reinterpret_cast<const float*>(base);const float* m=reinterpret_cast<const float*>(base+256);const float* s=reinterpret_cast<const float*>(base+14080);const float* f=reinterpret_cast<const float*>(base+14336);const float* j=reinterpret_cast<const float*>(base+18432);const float* d=reinterpret_cast<const float*>(base+76800);const float* t=reinterpret_cast<const float*>(base+77824);const double impratio=*reinterpret_cast<const double*>(base+78848);
 double* force=reinterpret_cast<double*>(base+79872);double* active=reinterpret_cast<double*>(base+81920);double* h=reinterpret_cast<double*>(base+83968);double* product=reinterpret_cast<double*>(base+90112);double* row=reinterpret_cast<double*>(base+188928);double* gradient=reinterpret_cast<double*>(base+189440);double* reaction=reinterpret_cast<double*>(base+189952);
 for(unsigned i=0;i<256;i++)force[i]=0.;
 mujoco_newton_fp64::cone(a,j,d,t,f,impratio,force,active,h);
 const uint32_t tick2=reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
 mujoco_newton_fp64::weighted_jacobian(j,active,h,product);
 const uint32_t tick3=reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
 for(unsigned i=lane;i<54;i+=lanes){mujoco_newton_fp64::matrix_row(i,m,j,product,row);noc_async_write_page(env*54+i,matrix_out,base+188928);noc_async_write_barrier();}
 const uint32_t tick4=reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
 if(lane==0){mujoco_newton_fp64::gradient(a,m,s,j,force,gradient,reaction);const uint32_t tick5=reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);gradient[54]=double(uint32_t(tick1-tick0));gradient[55]=double(uint32_t(tick2-tick1));gradient[56]=double(uint32_t(tick3-tick2));gradient[57]=double(uint32_t(tick4-tick3));gradient[58]=double(uint32_t(tick5-tick4));noc_async_write_page(env,gradient_out,base+189440);noc_async_write_page(env,force_out,base+79872);noc_async_write_page(env,reaction_out,base+189952);noc_async_write_barrier();}
 cb_push_back(0,48);cb_pop_front(0,48);
}
