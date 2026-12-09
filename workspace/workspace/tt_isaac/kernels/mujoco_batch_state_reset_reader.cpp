#include "api/dataflow/dataflow_api.h"
namespace {
constexpr auto a0=TensorAccessorArgs<0>();
constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
}
void kernel_main() {
  if (!get_arg_val<uint32_t>(3)) return;
  const auto source=TensorAccessor(a0,get_arg_val<uint32_t>(0));
  const auto target=TensorAccessor(a1,get_arg_val<uint32_t>(1));
  const unsigned env=get_arg_val<uint32_t>(2);
  cb_reserve_back(0,1);const uint32_t base=get_write_ptr(0);
  noc_async_read_page(env,source,base);noc_async_read_barrier();
  noc_async_write_page(env,target,base);noc_async_write_barrier();
  cb_push_back(0,1);cb_pop_front(0,1);
}
