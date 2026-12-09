#include "api/dataflow/dataflow_api.h"
#include "mujoco_precision_implicit.hpp"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
constexpr auto a6=TensorAccessorArgs<a5.next_compile_time_args_offset()>();
}
void kernel_main(){
  const auto mass=TensorAccessor(a0,get_arg_val<uint32_t>(0));
  const auto moment=TensorAccessor(a1,get_arg_val<uint32_t>(1));
  const auto smooth=TensorAccessor(a2,get_arg_val<uint32_t>(2));
  const auto constraint=TensorAccessor(a3,get_arg_val<uint32_t>(3));
  const auto metadata=TensorAccessor(a4,get_arg_val<uint32_t>(4));
  const auto output=TensorAccessor(a5,get_arg_val<uint32_t>(5));
  const auto rawout=TensorAccessor(a6,get_arg_val<uint32_t>(6));
  cb_reserve_back(0,16);const uint32_t base=get_write_ptr(0);
  for(unsigned row=0;row<54;row++)noc_async_read_page(row,mass,base+row*256);
  for(unsigned row=0;row<36;row++)noc_async_read_page(row,moment,base+14336+row*256);
  noc_async_read_page(0,smooth,base+23552);
  noc_async_read_page(0,constraint,base+23808);
  noc_async_read_page(0,metadata,base+24576);noc_async_read_barrier();
  auto* raw=reinterpret_cast<double*>(base+25856);
  for(unsigned i=0;i<64;i++)raw[i]=0.;
  int rank=mujoco_precision_implicit::solve(reinterpret_cast<const float*>(base),
      reinterpret_cast<const float*>(base+14336),reinterpret_cast<const float*>(base+23552),
      reinterpret_cast<const float*>(base+23808),reinterpret_cast<const double*>(base+24576),64,
      reinterpret_cast<double*>(base+26624),raw);
  raw[54]=double(rank);
  auto* out=reinterpret_cast<float*>(base+25600);
  for(unsigned i=0;i<64;i++)out[i]=i<54?float(raw[i]):0.f;
  noc_async_write_page(0,output,base+25600);noc_async_write_page(0,rawout,base+25856);
  noc_async_write_barrier();cb_push_back(0,16);cb_pop_front(0,16);
}
