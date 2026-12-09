#include "api/compute/compute_kernel_api.h"
#include "api/compile_time_args.h"
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr uint32_t kt = get_compile_time_arg_val(2);
    constexpr uint32_t slices = get_compile_time_arg_val(4);
    constexpr uint32_t tasks = get_compile_time_arg_val(5);
    constexpr uint32_t cores = get_compile_time_arg_val(6);
    constexpr uint32_t chunk = get_compile_time_arg_val(7);
    constexpr bool has_bias = get_compile_time_arg_val(8);
    CircularBuffer a(0), b(1), bias(2), output(3), accumulator(4);
    init_sfpu(1, 3);
    PACK((llk_pack_reconfig_l1_acc(false)));
    for (uint32_t task = get_arg_val<uint32_t>(0); task < tasks; task += cores) {
        const uint32_t first_m = (task % slices) * 8;
        const uint32_t rows = m - first_m < 8 ? m - first_m : 8;
        if constexpr (has_bias) bias.wait_front(1);
        for (uint32_t k0 = 0; k0 < kt; k0 += chunk) {
            b.wait_front(chunk);
            const bool last = k0 + chunk >= kt;
            for (uint32_t row = 0; row < rows; ++row) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < chunk; ++k) {
                    a.wait_front(1);
                    reconfig_data_format_srca(1);
                    copy_tile_init(1);
                    copy_tile(1, k, 1);
                    reconfig_data_format_srca(0);
                    // Full startup here would reset MATH/PACK semaphores
                    // while prior chunks are still in flight.
                    unary_bcast_init<BroadcastType::ROW>(0);
                    unary_bcast<BroadcastType::ROW>(0, 0, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(1, 2, k == 0 ? 0 : 1);
                    if (k != 0) {
                        add_binary_tile_init();
                        add_binary_tile(0, 1, 0);
                    }
                    a.pop_front(1);
                }
                sfpu_reduce_init<PoolType::SUM, DataFormat::Float32, true>();
                sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW, true>(0);
                if (k0 != 0) {
                    accumulator.wait_front(1);
                    reconfig_data_format_srca(4);
                    copy_tile_init(4);
                    copy_tile(4, 0, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                    accumulator.pop_front(1);
                }
                if (last) {
                    transpose_dest_init<true>(3);
                    transpose_dest<true>(0);
                    if constexpr (has_bias) {
                        reconfig_data_format_srca(2);
                        copy_tile_init(2);
                        copy_tile(2, 0, 1);
                        add_binary_tile_init();
                        add_binary_tile(0, 1, 0);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                if (last) {
                    output.reserve_back(1);
                    pack_reconfig_data_format(3);
                    pack_tile<true>(0, 3);
                    output.push_back(1);
                } else {
                    accumulator.reserve_back(1);
                    pack_reconfig_data_format(4);
                    pack_tile<true>(0, 4);
                    accumulator.push_back(1);
                }
                tile_regs_release();
            }
            b.pop_front(chunk);
        }
        if constexpr (has_bias) bias.pop_front(1);
    }
}
