#include "api/compute/compute_kernel_api.h"
#include "api/compile_time_args.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t tiles=get_compile_time_arg_val(0),cores=get_compile_time_arg_val(1);
    constexpr bool backward=get_compile_time_arg_val(2);
    CircularBuffer gb(0),ub(1),db(2),silu(3),dsilu(4),out(5),du(6);
    init_sfpu(0,5);
    PACK((llk_pack_reconfig_l1_acc(false)));
    for (uint32_t tile=get_arg_val<uint32_t>(0);tile<tiles;tile+=cores) {
        gb.wait_front(1);ub.wait_front(1);
        if constexpr (backward) db.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,0);
        sigmoid_tile_init();sigmoid_tile(0);
        reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,1);
        mul_binary_tile_init();mul_binary_tile(1,0,0);
        if constexpr (backward) {
            reconfig_data_format_srca(2);copy_init(2);copy_tile(2,0,1);
            reconfig_data_format_srca(1);copy_init(1);copy_tile(1,0,2);
            mul_binary_tile_init();mul_binary_tile(1,2,1);
            typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
            typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(1);
        }
        tile_regs_commit();tile_regs_wait();
        // Preserve the original PreciseSiLU pack, before the BF16 product.
        silu.reserve_back(1);pack_reconfig_data_format(3);pack_tile<true>(0,3);silu.push_back(1);
        if constexpr (backward) {
            dsilu.reserve_back(1);pack_reconfig_data_format(4);pack_tile<true>(1,4);dsilu.push_back(1);
        }
        tile_regs_release();
        silu.wait_front(1);
        if constexpr (backward) dsilu.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(3);copy_init(3);copy_tile(3,0,0);
        reconfig_data_format_srca(backward?2:1);copy_init(backward?2:1);copy_tile(backward?2:1,0,1);
        mul_binary_tile_init();mul_binary_tile(0,1,0);
        typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
        typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
        if constexpr (backward) {
            // Match dy_silu * sigmoid * (1 + gate * (1 - sigmoid)),
            // with only its original final SiLU-VJP pack.
            reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,2);
            sigmoid_tile_init();sigmoid_tile(2);
            reconfig_data_format_srca(4);copy_init(4);copy_tile(4,0,3);
            mul_binary_tile_init();mul_binary_tile(3,2,3);
            fill_tile_init();fill_tile(4,1.0f);
            sub_binary_tile_init();sub_binary_tile(4,2,2);
            reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,1);
            mul_binary_tile_init();mul_binary_tile(1,2,2);
            add_binary_tile_init();add_binary_tile(4,2,2);
            mul_binary_tile_init();mul_binary_tile(3,2,2);
        }
        tile_regs_commit();tile_regs_wait();
        out.reserve_back(1);pack_reconfig_data_format(5);pack_tile<true>(backward?2:0,5);out.push_back(1);
        if constexpr (backward) {
            du.reserve_back(1);pack_reconfig_data_format(6);pack_tile<true>(0,6);du.push_back(1);
        }
        tile_regs_release();
        silu.pop_front(1);gb.pop_front(1);ub.pop_front(1);
        if constexpr (backward) {dsilu.pop_front(1);db.pop_front(1);}
    }
}
