#include "api/dataflow/dataflow_api.h"
#include "mujoco_newton_split_assembly_v2.hpp"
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
 const auto meta=TensorAccessor(a7,get_arg_val<uint32_t>(7));
 const auto matrix_out=TensorAccessor(a8,get_arg_val<uint32_t>(8));
 const auto gradient_out=TensorAccessor(a9,get_arg_val<uint32_t>(9));
 const auto force_out=TensorAccessor(a10,get_arg_val<uint32_t>(10));
 const auto reaction_out=TensorAccessor(a11,get_arg_val<uint32_t>(11));
 const auto products=TensorAccessor(a12,get_arg_val<uint32_t>(12));
 const auto forces=TensorAccessor(a13,get_arg_val<uint32_t>(13));
 const auto grad_parts=TensorAccessor(a14,get_arg_val<uint32_t>(14));
 const auto reaction_parts=TensorAccessor(a15,get_arg_val<uint32_t>(15));(void)grad_parts;(void)reaction_parts;
 const unsigned env=get_arg_val<uint32_t>(16),lane=get_arg_val<uint32_t>(17),lanes=get_arg_val<uint32_t>(18);
 cb_reserve_back(0,56);const uint32_t base=get_write_ptr(0);
 noc_async_read_page(env,acc,base);
 for(unsigned r=0;r<54;r++)noc_async_read_page(env*54+r,mass,base+256+r*256);
 noc_async_read_page(env,smooth,base+14080);
 for(unsigned r=0;r<64;r++)noc_async_read_page(env*64+r,friction,base+14336+r*64);
 for(unsigned r=0;r<228;r++)noc_async_read_page(env*228+r,jac,base+18432+r*256);
 noc_async_read_page(env,weight,base+76800);noc_async_read_page(env,target,base+77824);noc_async_read_page(0,meta,base+78848);noc_async_read_barrier();
 const float* a=reinterpret_cast<const float*>(base);const float* m=reinterpret_cast<const float*>(base+256);const float* s=reinterpret_cast<const float*>(base+14080);const float* f=reinterpret_cast<const float*>(base+14336);const float* j=reinterpret_cast<const float*>(base+18432);const float* d=reinterpret_cast<const float*>(base+76800);const float* t=reinterpret_cast<const float*>(base+77824);const double impratio=*reinterpret_cast<const double*>(base+78848);
 double* force=reinterpret_cast<double*>(base+79872);double* active=reinterpret_cast<double*>(base+81920);double* h=reinterpret_cast<double*>(base+83968);double* product=reinterpret_cast<double*>(base+90112);double* row=reinterpret_cast<double*>(base+207872);double* gradient=reinterpret_cast<double*>(base+208384);double* reaction=reinterpret_cast<double*>(base+208896);
 (void)d;(void)t;(void)f;(void)impratio;(void)active;(void)h;
 for(unsigned row_id=0;row_id<228;row_id++)noc_async_read_page(env*228+row_id,products,base+90112+row_id*512);
 for(unsigned k=0;k<lanes;k++)noc_async_read_page(env*lanes+k,forces,base+210944+k*2048);
 noc_async_read_barrier();
 const auto* partial_force=reinterpret_cast<const double*>(base+210944);
 for(unsigned i=0;i<256;i++)force[i]=i<228?partial_force[((i<36?i:(i-36)/3)%lanes)*256+i]:0.;
 for(unsigned i=lane;i<54;i+=lanes){mujoco_newton_fp64::matrix_row(i,m,j,product,row);noc_async_write_page(env*54+i,matrix_out,base+207872);noc_async_write_barrier();}
 (void)gradient_out;(void)reaction_out;
 for(unsigned k=0;k<64;k++)gradient[k]=reaction[k]=0.;
 mujoco_newton_fp64::gradient(a,m,s,j,force,gradient,reaction,lane,lanes);
 noc_async_write_page(env*lanes+lane,grad_parts,base+208384);noc_async_write_page(env*lanes+lane,reaction_parts,base+208896);
 if(lane==0)noc_async_write_page(env,force_out,base+79872);
 noc_async_write_barrier();
 cb_push_back(0,56);cb_pop_front(0,56);
}
