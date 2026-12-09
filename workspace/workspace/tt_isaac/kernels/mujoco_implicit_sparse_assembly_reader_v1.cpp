#include "api/dataflow/dataflow_api.h"
#include "mujoco_implicit_sparse_assembly_v1.hpp"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
constexpr auto a6=TensorAccessorArgs<a5.next_compile_time_args_offset()>();
constexpr auto a7=TensorAccessorArgs<a6.next_compile_time_args_offset()>();
}
void kernel_main(){
  const auto mass=TensorAccessor(a0,get_arg_val<uint32_t>(0));
  const auto moment=TensorAccessor(a1,get_arg_val<uint32_t>(1));
  const auto smooth=TensorAccessor(a2,get_arg_val<uint32_t>(2));
  const auto constraint=TensorAccessor(a3,get_arg_val<uint32_t>(3));
  const auto metadata=TensorAccessor(a4,get_arg_val<uint32_t>(4));
  const auto output=TensorAccessor(a5,get_arg_val<uint32_t>(5));
  const auto rawout=TensorAccessor(a6,get_arg_val<uint32_t>(6));
  const auto status=TensorAccessor(a7,get_arg_val<uint32_t>(7));
  const unsigned env=get_arg_val<uint32_t>(8);
  cb_reserve_back(0,16);const uint32_t base=get_write_ptr(0);
  for(unsigned row=0;row<54;row++)noc_async_read_page(env*54+row,mass,base+row*256);
  for(unsigned row=0;row<36;row++)noc_async_read_page(env*36+row,moment,base+14336+row*256);
  noc_async_read_page(env,smooth,base+23552);
  noc_async_read_page(env,constraint,base+23808);
  noc_async_read_page(0,metadata,base+24576);noc_async_read_barrier();
  auto* raw=reinterpret_cast<double*>(base+25856);
  for(unsigned i=0;i<64;i++)raw[i]=0.;
  bool valid=true;
  const float* m=reinterpret_cast<const float*>(base);
  const float* v=reinterpret_cast<const float*>(base+14336);
  const float* f=reinterpret_cast<const float*>(base+23552);
  const float* c=reinterpret_cast<const float*>(base+23808);
  for(unsigned i=0;i<54;i++) {
    valid=valid && isfinite(f[i]) && isfinite(c[i]);
    for(unsigned j=0;j<54;j++)valid=valid && isfinite(m[i*64+j]);
    for(unsigned j=0;j<36;j++)valid=valid && isfinite(v[j*64+i]);
  }
  int rank=valid?mujoco_implicit_sparse_assembly_v1::solve(reinterpret_cast<const float*>(base),
      reinterpret_cast<const float*>(base+14336),reinterpret_cast<const float*>(base+23552),
      reinterpret_cast<const float*>(base+23808),reinterpret_cast<const double*>(base+24576),64,
      reinterpret_cast<double*>(base+26624),raw):0;
  valid=valid && rank==54;
  for(unsigned i=0;i<54;i++)valid=valid && isfinite(raw[i]);
  if(!valid)for(unsigned i=0;i<54;i++)raw[i]=NAN;
  raw[54]=double(rank);
  auto* out=reinterpret_cast<float*>(base+25600);
  for(unsigned i=0;i<64;i++)out[i]=i<54?float(raw[i]):0.f;
  noc_async_write_page(env,output,base+25600);noc_async_write_page(env,rawout,base+25856);
  auto* flags=reinterpret_cast<uint32_t*>(base+24064);
  for(unsigned i=0;i<8;i++)flags[i]=0;
  flags[0]=valid?0:1;flags[1]=rank;
  noc_async_write_page(env,status,base+24064);
  noc_async_write_barrier();cb_push_back(0,16);cb_pop_front(0,16);
}
