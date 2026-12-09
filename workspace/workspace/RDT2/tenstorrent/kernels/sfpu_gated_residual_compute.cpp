#include "api/compute/compute_kernel_api.h"
#include "api/compile_time_args.h"
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t tiles=get_compile_time_arg_val(0),cores=get_compile_time_arg_val(1);
    constexpr bool backward=get_compile_time_arg_val(2);
    CircularBuffer xb(0),hb(1),gb(2),out(3),product(4),dg(5);
    init_sfpu(0,3);
    PACK((llk_pack_reconfig_l1_acc(false)));
    for (uint32_t col=get_arg_val<uint32_t>(0);col<tiles;col+=cores) {
        xb.wait_front(1);hb.wait_front(1);gb.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(1);copy_init(1);copy_tile(1,0,1);
        reconfig_data_format_srca(2);
        unary_bcast_init<BroadcastType::ROW>(2);
        unary_bcast<BroadcastType::ROW>(2,0,2);
        mul_binary_tile_init();
        if constexpr (backward) {
            reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,0);
            mul_binary_tile(0,2,2);
            mul_binary_tile(0,1,0);
        } else {
            mul_binary_tile(1,2,0);
        }
        // FP32 DEST packing alone is not BF16 round-to-nearest-even at ties.
        typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
        typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
        if constexpr (backward) typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(2);
        tile_regs_commit();tile_regs_wait();
        product.reserve_back(1);pack_reconfig_data_format(4);pack_tile<true>(0,4);product.push_back(1);
        if constexpr (backward) {
            out.reserve_back(1);pack_reconfig_data_format(3);pack_tile<true>(2,3);out.push_back(1);
        }
        tile_regs_release();
        product.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(4);copy_init(4);copy_tile(4,0,0);
        if constexpr (backward) {
            sfpu_reduce_init<PoolType::SUM,DataFormat::Float32,true>();
            sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_COL,true>(0);
        } else {
            reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,1);
            add_binary_tile_init();add_binary_tile(0,1,0);
            typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
            typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
        }
        // Keep the existing column-sum kernel's final pack for gate adjoints.
        tile_regs_commit();tile_regs_wait();
        if constexpr (backward) {
            dg.reserve_back(1);pack_reconfig_data_format(5);pack_tile<true>(0,5);dg.push_back(1);
        } else {
            out.reserve_back(1);pack_reconfig_data_format(3);pack_tile<true>(0,3);out.push_back(1);
        }
        tile_regs_release();
        product.pop_front(1);xb.pop_front(1);hb.pop_front(1);gb.pop_front(1);
    }
}
