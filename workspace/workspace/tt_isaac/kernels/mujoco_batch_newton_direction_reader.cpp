#include "api/dataflow/dataflow_api.h"
#include "mujoco_precision_implicit.hpp"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
}
void kernel_main(){
 const auto input=TensorAccessor(a0,get_arg_val<uint32_t>(0));
 const auto gradient=TensorAccessor(a1,get_arg_val<uint32_t>(1));
 const auto output=TensorAccessor(a2,get_arg_val<uint32_t>(2));
 const auto rawout=TensorAccessor(a3,get_arg_val<uint32_t>(3));
 const unsigned env=get_arg_val<uint32_t>(4);
 cb_reserve_back(0,16);const uint32_t base=get_write_ptr(0);
 for(unsigned row=0;row<54;row++)noc_async_read_page(env*54+row,input,base+row*256);
 noc_async_read_page(env,gradient,base+14336);noc_async_read_barrier();
 const auto* a=reinterpret_cast<const float*>(base);
 const auto* g=reinterpret_cast<const float*>(base+14336);
 auto* out=reinterpret_cast<float*>(base+14848);
 auto* raw=reinterpret_cast<double*>(base+15360);
 auto* matrix=reinterpret_cast<double*>(base+16384);
 bool finite=true;
 for(unsigned i=0;i<64;i++)raw[i]=0.;
 for(unsigned i=0;i<54;i++){
  raw[i]=-double(g[i]);finite=finite&&isfinite(raw[i]);
  for(unsigned j=0;j<54;j++){
   double value=(double(a[i*64+j])+double(a[j*64+i]))*.5;
   matrix[i*54+j]=value;finite=finite&&isfinite(value);
  }
 }
 int rank=finite?mujoco_precision_implicit::mju_cholFactor(matrix,54,1e-15):0;
 if(rank==54)mujoco_precision_implicit::mju_cholSolve(raw,matrix,raw,54);
 else for(unsigned i=0;i<54;i++)raw[i]=NAN;
 raw[54]=double(rank);
 for(unsigned i=0;i<64;i++)out[i]=i<54?float(raw[i]):0.f;
 noc_async_write_page(env,output,base+14848);noc_async_write_page(env,rawout,base+15360);
 noc_async_write_barrier();cb_push_back(0,16);cb_pop_front(0,16);
}
