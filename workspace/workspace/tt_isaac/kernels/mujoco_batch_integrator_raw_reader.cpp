#include "api/dataflow/dataflow_api.h"
#include "mujoco_precision_integrator.hpp"

namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
}

void kernel_main() {
  const unsigned env=get_arg_val<uint32_t>(7);
  const auto acceleration=TensorAccessor(a0,get_arg_val<uint32_t>(0));
  const auto state=TensorAccessor(a1,get_arg_val<uint32_t>(1));
  const auto joints=TensorAccessor(a2,get_arg_val<uint32_t>(2));
  const auto position=TensorAccessor(a3,get_arg_val<uint32_t>(3));
  const auto velocity=TensorAccessor(a4,get_arg_val<uint32_t>(4));
  const auto time=TensorAccessor(a5,get_arg_val<uint32_t>(5));
  const uint32_t njnt=get_arg_val<uint32_t>(6);
  cb_reserve_back(0,2);const uint32_t base=get_write_ptr(0);
  noc_async_read_page(env,acceleration,base);
  noc_async_read_page(env,state,base+512);
  noc_async_read_page(0,joints,base+1536);
  noc_async_read_barrier();
  auto* raw=reinterpret_cast<double*>(base+512);
  const auto* acceleration64=reinterpret_cast<const double*>(base);
  for(unsigned i=0;i<54;i++)raw[57+i]+=acceleration64[i]*0.005;
  mujoco_precision::integrate_pos(njnt,reinterpret_cast<const int*>(base+1536),raw,raw+57,0.005);
  raw[111]+=0.005;
  auto* qpos=reinterpret_cast<float*>(base+2048);
  auto* qvel=reinterpret_cast<float*>(base+2304);
  auto* clock=reinterpret_cast<float*>(base+2560);
  for(unsigned i=0;i<64;i++){qpos[i]=0.f;qvel[i]=0.f;}
  for(unsigned i=0;i<8;i++)clock[i]=0.f;
  for(unsigned i=0;i<57;i++)qpos[i]=float(raw[i]);
  for(unsigned i=0;i<54;i++)qvel[i]=float(raw[57+i]);
  clock[0]=float(raw[111]);
  noc_async_write_page(env,state,base+512);
  noc_async_write_page(env,position,base+2048);
  noc_async_write_page(env,velocity,base+2304);
  noc_async_write_page(env,time,base+2560);
  noc_async_write_barrier();cb_push_back(0,2);cb_pop_front(0,2);
}
