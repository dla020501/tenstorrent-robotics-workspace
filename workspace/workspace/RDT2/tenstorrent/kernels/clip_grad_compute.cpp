#include "api/compute/compute_kernel_api.h"
#include "api/compile_time_args.h"
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/isinf_isnan.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/where.h"
#include "api/compute/mask.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t phase=get_compile_time_arg_val(2);
    constexpr bool partition=get_compile_time_arg_val(3);
    CircularBuffer input(0),mask(1),output(3),local_norm(4),coef_output(5);
    init_sfpu(0,3);
    PACK((llk_pack_reconfig_l1_acc(false)));
    if constexpr (phase==1) {
        tile_regs_acquire();
        for (uint32_t i=0;i<get_compile_time_arg_val(0);++i) {
            input.wait_front(1);
            reconfig_data_format_srca(0);unary_bcast_init<BroadcastType::SCALAR>(0);
            unary_bcast<BroadcastType::SCALAR>(0,0,0);
            mul_binary_tile_init();mul_binary_tile(0,0,i==0?2:0);
            if (i) {add_binary_tile_init();add_binary_tile(2,0,2);}
            input.pop_front(1);
        }
        sqrt_tile_init();sqrt_tile(2);
        tile_regs_commit();tile_regs_wait();
        output.reserve_back(1);pack_reconfig_data_format(3);pack_tile<true>(2,3);output.push_back(1);
        local_norm.reserve_back(1);pack_reconfig_data_format(4);pack_tile<true>(2,4);local_norm.push_back(1);
        tile_regs_release();
        local_norm.wait_front(1);tile_regs_acquire();
        reconfig_data_format_srca(4);copy_init(4);copy_tile(4,0,0);
        add_unary_tile(0,0x358637bd); // FP32 1e-6, matching torch clip_grad_norm_.
        recip_tile_init();recip_tile(0);
        mul_unary_tile(0,get_compile_time_arg_val(1));
        clamp_tile_init();clamp_tile(0,0x00000000,0x3f800000);
        // Hardware clamp maps NaN to a bound; torch clamp preserves NaN.
        reconfig_data_format_srca(4);copy_init(4);copy_tile(4,0,1);copy_tile(4,0,2);
        isnan_tile_init();isnan_tile(1);
        where_tile_init();where_tile<DataFormat::Float32>(1,2,0,0);
        tile_regs_commit();tile_regs_wait();
        coef_output.reserve_back(1);pack_reconfig_data_format(5);pack_tile<true>(0,5);coef_output.push_back(1);
        tile_regs_release();local_norm.pop_front(1);
    } else {
        if constexpr (phase==2) local_norm.wait_front(1);
        for (uint32_t p=0;p<get_arg_val<uint32_t>(0);++p) {
            const uint32_t offset=1+(partition?6:4)*p;
            const uint32_t rows=get_arg_val<uint32_t>(offset+1),cols=get_arg_val<uint32_t>(offset+2);
            const uint32_t mt=(rows+31)/32,nt=(cols+31)/32;
            mask.wait_front(4);
            if constexpr (phase==0) tile_regs_acquire();
            const uint32_t first=partition?get_arg_val<uint32_t>(offset+4):0;
            const uint32_t count=partition?get_arg_val<uint32_t>(offset+5):mt*nt;
            for (uint32_t tile=first;tile<first+count;++tile) {
                input.wait_front(1);
                if constexpr (phase==2) tile_regs_acquire();
                reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,0);
                const uint32_t variant=(tile/nt==mt-1?1:0)|(tile%nt==nt-1?2:0);
                reconfig_data_format_srca(1);copy_init(1);copy_tile(1,variant,1);
                mask_tile_init();mask_tile(0,1);
                if constexpr (phase==0) {
                    mul_binary_tile_init();mul_binary_tile(0,0,tile==first?2:0);
                    if (tile!=first) {add_binary_tile_init();add_binary_tile(2,0,2);}
                } else {
                    reconfig_data_format_srca(4);unary_bcast_init<BroadcastType::SCALAR>(4);
                    unary_bcast<BroadcastType::SCALAR>(4,0,1);
                    mul_binary_tile_init();mul_binary_tile(0,1,0);
                    tile_regs_commit();tile_regs_wait();
                    output.reserve_back(1);pack_reconfig_data_format(3);pack_tile<true>(0,3);output.push_back(1);
                    tile_regs_release();
                }
                input.pop_front(1);
            }
            if constexpr (phase==0) {
                sfpu_reduce_init<PoolType::SUM,DataFormat::Float32,true>();
                sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW,true>(2);
                sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_COL,true>(2);
                sqrt_tile_init();sqrt_tile(2);
                tile_regs_commit();tile_regs_wait();
                output.reserve_back(1);pack_reconfig_data_format(3);pack_tile<true>(2,3);output.push_back(1);
                tile_regs_release();
            }
            mask.pop_front(4);
        }
        if constexpr (phase==2) local_norm.pop_front(1);
    }
}
