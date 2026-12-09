#include "api/compute/compute_kernel_api.h"
#include "api/compile_time_args.h"
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    constexpr uint32_t tiles = get_compile_time_arg_val(1);
    constexpr uint32_t cores = get_compile_time_arg_val(2);
    constexpr bool backward = get_compile_time_arg_val(3);
    constexpr uint32_t inv_width = get_compile_time_arg_val(4);
    constexpr uint32_t epsilon = get_compile_time_arg_val(5);
    CircularBuffer input(0),gradient(1),inverse(2),output(3),correction(4),saved_inverse(5);
    init_sfpu(0,3);
    PACK((llk_pack_reconfig_l1_acc(false)));
    for (uint32_t row=get_arg_val<uint32_t>(0);row<groups;row+=cores) {
        if constexpr (backward) inverse.wait_front(1);
        tile_regs_acquire();
        for (uint32_t col=0;col<tiles;++col) {
            input.wait_front(1);
            reconfig_data_format_srca(0);
            copy_init(0);
            copy_tile(0,0,0);
            if constexpr (backward) {
                gradient.wait_front(1);
                reconfig_data_format_srca(1);
                copy_init(1);
                copy_tile(1,0,1);
            }
            mul_binary_tile_init();
            mul_binary_tile(0,backward?1:0,col==0?2:0);
            if (col!=0) {
                add_binary_tile_init();
                add_binary_tile(2,0,2);
            }
            input.pop_front(1);
            if constexpr (backward) gradient.pop_front(1);
        }
        sfpu_reduce_init<PoolType::SUM,DataFormat::Float32,true>();
        sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW,true>(2);
        mul_unary_tile(2,inv_width);
        if constexpr (backward) {
            reconfig_data_format_srca(2);
            copy_init(2);
            copy_tile(2,0,0);
            mul_binary_tile_init();
            mul_binary_tile(0,0,0);
            mul_binary_tile(2,0,2);
        } else {
            add_unary_tile(2,epsilon);
            rsqrt_tile_init();
            rsqrt_tile(2);
        }
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (backward) {
            correction.reserve_back(1);
            pack_reconfig_data_format(4);
            pack_tile<true>(2,4);
            correction.push_back(1);
        } else {
            inverse.reserve_back(1);
            pack_reconfig_data_format(2);
            pack_tile<true>(2,2);
            inverse.push_back(1);
            saved_inverse.reserve_back(1);
            pack_reconfig_data_format(5);
            pack_tile<true>(2,5);
            saved_inverse.push_back(1);
        }
        tile_regs_release();
        inverse.wait_front(1);
        if constexpr (backward) correction.wait_front(1);
        for (uint32_t col=0;col<tiles;++col) {
            input.wait_front(1);
            if constexpr (backward) gradient.wait_front(1);
            tile_regs_acquire();
            reconfig_data_format_srca(0);
            copy_init(0);
            copy_tile(0,0,0);
            if constexpr (backward) {
                reconfig_data_format_srca(1);
                copy_init(1);
                copy_tile(1,0,1);
                reconfig_data_format_srca(4);
                unary_bcast_init<BroadcastType::COL>(4);
                unary_bcast<BroadcastType::COL>(4,0,2);
                mul_binary_tile_init();
                mul_binary_tile(0,2,0);
                sub_binary_tile_init();
                sub_binary_tile(1,0,0);
            }
            reconfig_data_format_srca(2);
            unary_bcast_init<BroadcastType::COL>(2);
            unary_bcast<BroadcastType::COL>(2,0,1);
            mul_binary_tile_init();
            mul_binary_tile(0,1,0);
            tile_regs_commit();
            tile_regs_wait();
            output.reserve_back(1);
            pack_reconfig_data_format(3);
            pack_tile<true>(0,3);
            output.push_back(1);
            tile_regs_release();
            input.pop_front(1);
            if constexpr (backward) gradient.pop_front(1);
        }
        inverse.pop_front(1);
        if constexpr (backward) correction.pop_front(1);
    }
}
