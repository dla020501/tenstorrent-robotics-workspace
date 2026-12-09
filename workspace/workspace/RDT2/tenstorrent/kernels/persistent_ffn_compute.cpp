#include "api/compute/compute_kernel_api.h"
#include "persistent_ffn_phase.hpp"
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/circular_buffer.h"

template<uint32_t I>
void compute_phase() {
    constexpr auto p=ffn_phase<I>();
    constexpr uint32_t cores=get_ct_arg<0>(),phases=get_ct_arg<1>();
    const uint32_t core=get_arg_val<uint32_t>(0);
    CircularBuffer a(0),b(1),d(2),linear_out(3),accumulator(4),silu(7),dsilu(8),out(9),du(10);
    if constexpr (p.op==0) {
        constexpr uint32_t kt=p.k/32,nt=p.n/32,slices=p.m/8,chunk=kt<8?kt:8;
        for (uint32_t task=core;task<nt*slices;task+=cores) {
            for (uint32_t k0=0;k0<kt;k0+=chunk) {
                b.wait_front(chunk);
                constexpr uint32_t rows=8;
                const bool last=k0+chunk>=kt;
                for (uint32_t row=0;row<rows;++row) {
                    tile_regs_acquire();
                    for (uint32_t k=0;k<chunk;++k) {
                        a.wait_front(1);
                        reconfig_data_format_srca(1);copy_init(1);copy_tile(1,k,1);
                        if constexpr (p.tb) {transpose_dest_init<true>(3);transpose_dest<true>(1);}
                        reconfig_data_format_srca(0);
                        unary_bcast_init<BroadcastType::ROW>(0);unary_bcast<BroadcastType::ROW>(0,0,2);
                        mul_binary_tile_init();mul_binary_tile(1,2,k==0?0:1);
                        if (k!=0) {add_binary_tile_init();add_binary_tile(0,1,0);}
                        a.pop_front(1);
                    }
                    sfpu_reduce_init<PoolType::SUM,DataFormat::Float32,true>();
                    sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW,true>(0);
                    if (k0!=0) {
                        accumulator.wait_front(1);
                        reconfig_data_format_srca(4);copy_init(4);copy_tile(4,0,1);
                        add_binary_tile_init();add_binary_tile(0,1,0);
                        accumulator.pop_front(1);
                    }
                    if (last) {transpose_dest_init<true>(3);transpose_dest<true>(0);}
                    tile_regs_commit();tile_regs_wait();
                    if (last) {
                        linear_out.reserve_back(1);pack_reconfig_data_format(3);pack_tile<true>(0,3);linear_out.push_back(1);
                    } else {
                        accumulator.reserve_back(1);pack_reconfig_data_format(4);pack_tile<true>(0,4);accumulator.push_back(1);
                    }
                    tile_regs_release();
                }
                b.pop_front(chunk);
            }
        }
    } else {
        for (uint32_t tile=core;tile<(p.m/32)*(p.n/32);tile+=cores) {
            a.wait_front(1);b.wait_front(1);
            if constexpr (p.op==3) {
                tile_regs_acquire();
                reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,0);
                reconfig_data_format_srca(1);copy_init(1);copy_tile(1,0,1);
                add_binary_tile_init();add_binary_tile(0,1,0);
                typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
                typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
                tile_regs_commit();tile_regs_wait();
                out.reserve_back(1);pack_reconfig_data_format(9);pack_tile<true>(0,9);out.push_back(1);
                tile_regs_release();
            } else {
                if constexpr (p.op==2) d.wait_front(1);
                tile_regs_acquire();
                reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,0);
                sigmoid_tile_init();sigmoid_tile(0);
                reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,1);
                mul_binary_tile_init();mul_binary_tile(1,0,0);
                if constexpr (p.op==2) {
                    reconfig_data_format_srca(2);copy_init(2);copy_tile(2,0,1);
                    reconfig_data_format_srca(1);copy_init(1);copy_tile(1,0,2);
                    mul_binary_tile_init();mul_binary_tile(1,2,1);
                    typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
                    typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(1);
                }
                tile_regs_commit();tile_regs_wait();
                silu.reserve_back(1);pack_reconfig_data_format(7);pack_tile<true>(0,7);silu.push_back(1);
                if constexpr (p.op==2) {
                    dsilu.reserve_back(1);pack_reconfig_data_format(8);pack_tile<true>(1,8);dsilu.push_back(1);
                }
                tile_regs_release();
                silu.wait_front(1);
                if constexpr (p.op==2) dsilu.wait_front(1);
                tile_regs_acquire();
                reconfig_data_format_srca(7);copy_init(7);copy_tile(7,0,0);
                reconfig_data_format_srca(p.op==2?2:1);copy_init(p.op==2?2:1);copy_tile(p.op==2?2:1,0,1);
                mul_binary_tile_init();mul_binary_tile(0,1,0);
                typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
                typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
                if constexpr (p.op==2) {
                    reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,2);
                    sigmoid_tile_init();sigmoid_tile(2);
                    reconfig_data_format_srca(8);copy_init(8);copy_tile(8,0,3);
                    mul_binary_tile_init();mul_binary_tile(3,2,3);
                    fill_tile_init();fill_tile(4,1.0f);
                    sub_binary_tile_init();sub_binary_tile(4,2,2);
                    reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,1);
                    mul_binary_tile_init();mul_binary_tile(1,2,2);
                    add_binary_tile_init();add_binary_tile(4,2,2);
                    mul_binary_tile_init();mul_binary_tile(3,2,2);
                }
                tile_regs_commit();tile_regs_wait();
                out.reserve_back(1);pack_reconfig_data_format(9);pack_tile<true>(p.op==2?2:0,9);out.push_back(1);
                if constexpr (p.op==2) {
                    du.reserve_back(1);pack_reconfig_data_format(10);pack_tile<true>(0,10);du.push_back(1);
                }
                tile_regs_release();silu.pop_front(1);
                if constexpr (p.op==2) {dsilu.pop_front(1);d.pop_front(1);}
            }
            a.pop_front(1);b.pop_front(1);
        }
    }
    constexpr uint32_t tasks=p.op==0?(p.n/32)*(p.m/8):(p.m/32)*(p.n/32);
    const uint32_t local=core<tasks?(tasks-1-core)/cores+1:0;
    constexpr uint32_t kt=p.k/32,chunk=kt<8?kt:8;
    uint32_t pages=local;
    if constexpr (p.op==0) pages*=((kt+chunk-1)/chunk)*chunk;
    const uint32_t padding=(8-pages%8)%8;
    if (padding) {b.wait_front(padding);b.pop_front(padding);}
    if constexpr (I+1<phases) compute_phase<I+1>();
}

void kernel_main() {
    init_sfpu(1,3);
    PACK((llk_pack_reconfig_l1_acc(false)));
    compute_phase<0>();
}
