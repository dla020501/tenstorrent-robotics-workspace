#pragma GCC optimize ("Os", "fp-contract=off")
#include "api/dataflow/dataflow_api.h"
#include "mujoco_precision_kinematics.hpp"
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
template<class Accessor> void write_field(const Accessor& output,const double* value,unsigned rows,unsigned width,uint32_t scratch,unsigned env) {
  auto* page=reinterpret_cast<float*>(scratch);
  for(unsigned row=0;row<rows;row++) {
    for(unsigned col=0;col<64;col++)page[col]=0.f;
    for(unsigned col=0;col<width;col++)page[col]=float(value[row*width+col]);
    noc_async_write_page(env*rows+row,output,scratch);noc_async_write_barrier();
  }
}
}
void kernel_main() {
  const unsigned env=get_arg_val<uint32_t>(16);
  const auto state=TensorAccessor(a0,get_arg_val<uint32_t>(0));
  const auto real=TensorAccessor(a1,get_arg_val<uint32_t>(1));
  const auto integer=TensorAccessor(a2,get_arg_val<uint32_t>(2));
  cb_reserve_back(0,16);const uint32_t base=get_write_ptr(0);
  noc_async_read_page(env,state,base+53248);
  noc_async_read_page(0,real,base+32768);
  noc_async_read_page(1,real,base+40960);
  noc_async_read_page(0,integer,base+49152);
  noc_async_read_barrier();
  auto* work=reinterpret_cast<double*>(base);
  for(unsigned i=0;i<3328;i++)work[i]=0.;
  mujoco_precision_fk::mjModel model;mujoco_precision_fk::mjData data;
  mujoco_precision_fk::bind(model,data,reinterpret_cast<double*>(base+32768),reinterpret_cast<int*>(base+49152),work);
  auto* qpos=reinterpret_cast<const double*>(base+53248);
  for(unsigned i=0;i<57;i++)data.qpos[i]=qpos[i];
  mujoco_precision_fk::mj_kinematics(&model,&data);
  work[mujoco_precision_fk::WORK_DOUBLES]=double(data.error);
  if(data.error)data.qpos[0]=NAN;
  write_field(TensorAccessor(a3,get_arg_val<uint32_t>(3)),data.qpos,1,57,base+57344,env);
  write_field(TensorAccessor(a4,get_arg_val<uint32_t>(4)),data.xpos,54,3,base+57344,env);
  write_field(TensorAccessor(a5,get_arg_val<uint32_t>(5)),data.xquat,54,4,base+57344,env);
  write_field(TensorAccessor(a6,get_arg_val<uint32_t>(6)),data.xmat,162,3,base+57344,env);
  write_field(TensorAccessor(a7,get_arg_val<uint32_t>(7)),data.xipos,54,3,base+57344,env);
  write_field(TensorAccessor(a8,get_arg_val<uint32_t>(8)),data.ximat,162,3,base+57344,env);
  write_field(TensorAccessor(a9,get_arg_val<uint32_t>(9)),data.xanchor,39,3,base+57344,env);
  write_field(TensorAccessor(a10,get_arg_val<uint32_t>(10)),data.xaxis,39,3,base+57344,env);
  write_field(TensorAccessor(a11,get_arg_val<uint32_t>(11)),data.geom_xpos,118,3,base+57344,env);
  write_field(TensorAccessor(a12,get_arg_val<uint32_t>(12)),data.geom_xmat,354,3,base+57344,env);
  write_field(TensorAccessor(a13,get_arg_val<uint32_t>(13)),data.site_xpos,2,3,base+57344,env);
  write_field(TensorAccessor(a14,get_arg_val<uint32_t>(14)),data.site_xmat,6,3,base+57344,env);
  const auto raw=TensorAccessor(a15,get_arg_val<uint32_t>(15));
  for(unsigned row=0;row<26;row++)noc_async_write_page(env*26+row,raw,base+row*1024);
  noc_async_write_barrier();cb_push_back(0,16);cb_pop_front(0,16);
}
