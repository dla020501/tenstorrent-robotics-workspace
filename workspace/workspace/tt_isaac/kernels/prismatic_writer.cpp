#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const auto q = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(0));
    constexpr auto w_args = TensorAccessorArgs<TensorAccessorArgs<0>::next_compile_time_args_offset()>();
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(1));
    constexpr auto x_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(2));
    const uint32_t tile = get_arg_val<uint32_t>(3);
    cb_wait_front(16, 1); cb_wait_front(17, 1); cb_wait_front(18, 1);
    noc_async_write_page(tile, q, get_read_ptr(16));
    noc_async_write_page(tile, w, get_read_ptr(17));
    noc_async_write_page(tile, x, get_read_ptr(18));
    noc_async_write_barrier();
    cb_pop_front(16, 1); cb_pop_front(17, 1); cb_pop_front(18, 1);
}
