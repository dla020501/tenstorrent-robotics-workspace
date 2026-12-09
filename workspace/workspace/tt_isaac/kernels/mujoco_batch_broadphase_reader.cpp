#include "api/dataflow/dataflow_api.h"
#include "mujoco_broadphase_math.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3=TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4=TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5=TensorAccessorArgs<a4.next_compile_time_args_offset()>();
}
void kernel_main() {
  const unsigned env=get_arg_val<uint32_t>(6);
  const auto meta=TensorAccessor(a0,get_arg_val<uint32_t>(0));
  const auto positions=TensorAccessor(a1,get_arg_val<uint32_t>(1));
  const auto rotations=TensorAccessor(a2,get_arg_val<uint32_t>(2));
  const auto pair_output=TensorAccessor(a3,get_arg_val<uint32_t>(3));
  const auto group_output=TensorAccessor(a4,get_arg_val<uint32_t>(4));
  const auto status_output=TensorAccessor(a5,get_arg_val<uint32_t>(5));
  cb_reserve_back(0,16);const uint32_t base=get_write_ptr(0);
  for (unsigned i=0;i<35;++i) noc_async_read_page(i,meta,base+i*1024);
  for (unsigned i=0;i<3;++i) noc_async_read_page(env*3+i,positions,base+35840+i*512);
  for (unsigned i=0;i<9;++i) noc_async_read_page(env*9+i,rotations,base+37376+i*512);
  noc_async_read_barrier();
  const auto* words=reinterpret_cast<const unsigned*>(base);
  auto* hit=reinterpret_cast<unsigned*>(base+47648);
  auto* active=reinterpret_cast<unsigned*>(base+57888);
  auto* status=reinterpret_cast<unsigned*>(base+58656);
  for (unsigned i=0;i<2560;++i) hit[i]=0;
  for (unsigned i=0;i<192;++i) active[i]=0;
  for (unsigned i=0;i<8;++i) status[i]=0;
  bool good=mujoco_broadphase::evaluate(
    reinterpret_cast<const float*>(base+35840),reinterpret_cast<const float*>(base+37376),
    reinterpret_cast<const double*>(base),words+1416,words+1534,words+6338,
    118,2402,185,*reinterpret_cast<const double*>(words+8740),
    reinterpret_cast<double*>(base+41984),reinterpret_cast<double*>(base+44816),hit,active);
  status[0]=!good;
  // Never silently cull contacts on an invalid input. The caller must reject status.
  if (!good) {
    for (unsigned i=0;i<2402;++i) hit[i]=1;
    for (unsigned i=0;i<185;++i) active[i]=1;
  }
  for (unsigned i=0;i<10;++i) noc_async_write_page(env*10+i,pair_output,base+47648+i*1024);
  noc_async_write_page(env,group_output,base+57888);
  noc_async_write_page(env,status_output,base+58656);
  noc_async_write_barrier();cb_push_back(0,16);cb_pop_front(0,16);
}
