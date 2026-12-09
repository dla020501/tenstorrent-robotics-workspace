#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compile_time_args.h"
#include "api/compute/bcast.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t groups=get_compile_time_arg_val(0),tiles=get_compile_time_arg_val(1),cores=get_compile_time_arg_val(4);
    constexpr bool backward=get_compile_time_arg_val(5);
    constexpr uint32_t scale=get_compile_time_arg_val(6);
    CircularBuffer values(0),maximum(2),normalizer(3),output(4),target_logits(5);
    compute_kernel_hw_startup(0,0,4);PACK((llk_pack_reconfig_l1_acc(false)));
    for (uint32_t group=get_arg_val<uint32_t>(0);group<groups;group+=cores) {
        tile_regs_acquire();
        for (uint32_t col=0;col<tiles;++col) {
            values.wait_front(1);reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,col?1:0);
            if (col) {binary_max_tile_init();binary_max_tile(0,1,0);}
            values.pop_front(1);
        }
        sfpu_reduce_init<PoolType::MAX,DataFormat::Float32,true>();
        sfpu_reduce<PoolType::MAX,DataFormat::Float32,ReduceDim::REDUCE_ROW,true>(0);
        tile_regs_commit();tile_regs_wait();maximum.reserve_back(1);
        pack_reconfig_data_format(2);pack_tile<true>(0,2);maximum.push_back(1);tile_regs_release();
        maximum.wait_front(1);tile_regs_acquire();
        reconfig_data_format_srca(2);reconfig_data_format_srcb(2);
        unary_bcast_init<BroadcastType::COL>(2);unary_bcast<BroadcastType::COL>(2,0,3);
        for (uint32_t col=0;col<tiles;++col) {
            values.wait_front(1);reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,col?1:0);
            sub_binary_tile_init();sub_binary_tile(col?1:0,3,col?1:0);
            exp_tile_init<false>();exp_tile<false>(col?1:0);
            if (col) {add_binary_tile_init();add_binary_tile(0,1,0);}
            values.pop_front(1);
        }
        sfpu_reduce_init<PoolType::SUM,DataFormat::Float32,true>();
        sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW,true>(0);
        if constexpr (backward) {recip_tile_init();recip_tile(0);}
        else {log_tile_init();log_tile(0);}
        tile_regs_commit();tile_regs_wait();normalizer.reserve_back(1);
        pack_reconfig_data_format(3);pack_tile<true>(0,3);normalizer.push_back(1);tile_regs_release();
        normalizer.wait_front(1);
        if constexpr (!backward) {
            target_logits.wait_front(1);tile_regs_acquire();
            reconfig_data_format_srca(2);copy_init(2);copy_tile(2,0,0);
            reconfig_data_format_srca(3);copy_init(3);copy_tile(3,0,1);
            add_binary_tile_init();add_binary_tile(0,1,0);
            reconfig_data_format_srca(5);copy_init(5);copy_tile(5,0,1);
            sub_binary_tile_init();sub_binary_tile(0,1,0);
            tile_regs_commit();tile_regs_wait();output.reserve_back(1);
            pack_reconfig_data_format(4);pack_tile<true>(0,4);output.push_back(1);tile_regs_release();
            target_logits.pop_front(1);
        } else {
            for (uint32_t col=0;col<tiles;++col) {
                values.wait_front(1);tile_regs_acquire();
                reconfig_data_format_srca(2);reconfig_data_format_srcb(2);
                unary_bcast_init<BroadcastType::COL>(2);unary_bcast<BroadcastType::COL>(2,0,1);
                reconfig_data_format_srca(3);reconfig_data_format_srcb(3);
                unary_bcast_init<BroadcastType::COL>(3);unary_bcast<BroadcastType::COL>(3,0,2);
                reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,0);
                sub_binary_tile_init();sub_binary_tile(0,1,0);
                exp_tile_init<false>();exp_tile<false>(0);
                mul_binary_tile_init();mul_binary_tile(0,2,0);
                binop_with_scalar_tile_init();mul_unary_tile(0,scale);
                tile_regs_commit();tile_regs_wait();output.reserve_back(1);
                pack_reconfig_data_format(4);pack_tile<true>(0,4);output.push_back(1);tile_regs_release();values.pop_front(1);
            }
        }
        maximum.pop_front(1);normalizer.pop_front(1);
    }
}
