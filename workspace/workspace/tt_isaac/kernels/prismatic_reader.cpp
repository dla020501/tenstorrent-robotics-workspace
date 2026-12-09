#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const auto q = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(0));
    constexpr auto w_args = TensorAccessorArgs<TensorAccessorArgs<0>::next_compile_time_args_offset()>();
    const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(1));
    constexpr auto a_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto a = TensorAccessor(a_args, get_arg_val<uint32_t>(2));
    const uint32_t tile = get_arg_val<uint32_t>(3);
    cb_reserve_back(0, 1); cb_reserve_back(1, 1); cb_reserve_back(2, 1);
    noc_async_read_page(tile, q, get_write_ptr(0));
    noc_async_read_page(tile, w, get_write_ptr(1));
    noc_async_read_page(tile, a, get_write_ptr(2));
    noc_async_read_barrier();
    cb_push_back(0, 1); cb_push_back(1, 1); cb_push_back(2, 1);
}
