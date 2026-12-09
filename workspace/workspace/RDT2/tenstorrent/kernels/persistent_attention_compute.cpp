#include "api/compute/compute_kernel_api.h"
#include "persistent_attention_phase.hpp"
#include "api/compute/bcast.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/where.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/circular_buffer.h"

template<uint32_t I>
void compute_phase() {
    constexpr auto p=attention_phase<I>();
    constexpr uint32_t cores=get_ct_arg<0>(),phases=get_ct_arg<1>();
    const uint32_t core=get_arg_val<uint32_t>(0);
    CircularBuffer a(0),b(1),linear_out(3),accumulator(4),bfout(8),sx(9),sy(10),score(11),maximum(12),inverse(13),soft_out(14);
    if constexpr (p.op==0) {
        constexpr uint32_t kt=p.k/32,nt=p.n/32,slices=p.m/8,chunk=kt<8?kt:8;
        for (uint32_t task=core;task<p.heads*nt*slices;task+=cores) {
            for (uint32_t k0=0;k0<kt;k0+=chunk) {
                b.wait_front(chunk);
                const bool last=k0+chunk>=kt;
                for (uint32_t row=0;row<8;++row) {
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
                    if (last) {
                        transpose_dest_init<true>(3);transpose_dest<true>(0);
                        if constexpr (p.cast) {
                            typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
                            typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
                        }
                    }
                    tile_regs_commit();tile_regs_wait();
                    if (last) {
                        if constexpr (p.cast) {
                            bfout.reserve_back(1);pack_reconfig_data_format(8);pack_tile<true>(0,8);bfout.push_back(1);
                        } else {
                            linear_out.reserve_back(1);pack_reconfig_data_format(3);pack_tile<true>(0,3);linear_out.push_back(1);
                        }
                    } else {
                        accumulator.reserve_back(1);pack_reconfig_data_format(4);pack_tile<true>(0,4);accumulator.push_back(1);
                    }
                    tile_regs_release();
                }
                b.pop_front(chunk);
            }
        }
    } else if constexpr (p.op==3) {
        for (uint32_t tile=core;tile<p.heads*(p.m/32)*(p.n/32);tile+=cores) {
            a.wait_front(1);b.wait_front(1);
            tile_regs_acquire();
            reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,0);
            reconfig_data_format_srca(1);copy_init(1);copy_tile(1,0,1);
            add_binary_tile_init();add_binary_tile(0,1,0);
            typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
            typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
            tile_regs_commit();tile_regs_wait();
            bfout.reserve_back(1);pack_reconfig_data_format(8);pack_tile<true>(0,8);bfout.push_back(1);
            tile_regs_release();a.pop_front(1);b.pop_front(1);
        }
    } else {
        constexpr uint32_t columns=p.n/32;
        for (uint32_t head=core;head<p.heads;head+=cores) {
            sx.wait_front(columns);sy.wait_front(columns);
            if constexpr (p.op==1) {
                score.reserve_back(columns);
                for (uint32_t col=0;col<columns;++col) {
                    tile_regs_acquire();
                    reconfig_data_format_srca(9);copy_init(9);copy_tile(9,col,0);
                    fill_tile_init();fill_tile(1,0.08838834764831845f);
                    mul_binary_tile_init();mul_binary_tile(0,1,0);
                    reconfig_data_format_srca(10);copy_init(10);copy_tile(10,col,1);
                    fill_tile_init();fill_tile(2,-1.0e9f);
                    where_tile_init();where_tile<DataFormat::Float32>(1,0,2,0);
                    tile_regs_commit();tile_regs_wait();pack_reconfig_data_format(11);pack_tile<true>(0,11,col);
                    tile_regs_release();
                }
                score.push_back(columns);score.wait_front(columns);
                tile_regs_acquire();
                reconfig_data_format_srca(11);copy_init(11);copy_tile(11,0,0);
                for (uint32_t col=1;col<columns;++col) {
                    copy_init(11);copy_tile(11,col,1);
                    binary_max_tile_init();binary_max_tile(0,1,0);
                }
                sfpu_reduce_init<PoolType::MAX,DataFormat::Float32,true>();
                sfpu_reduce<PoolType::MAX,DataFormat::Float32,ReduceDim::REDUCE_ROW,true>(0);
                tile_regs_commit();tile_regs_wait();
                maximum.reserve_back(1);pack_reconfig_data_format(12);pack_tile<true>(0,12);maximum.push_back(1);
                tile_regs_release();maximum.wait_front(1);
                tile_regs_acquire();
                reconfig_data_format_srca(12);unary_bcast_init<BroadcastType::COL>(12);unary_bcast<BroadcastType::COL>(12,0,2);
                reconfig_data_format_srca(11);copy_init(11);copy_tile(11,0,0);
                sub_binary_tile_init();sub_binary_tile(0,2,0);exp_tile_init();exp_tile(0);
                for (uint32_t col=1;col<columns;++col) {
                    reconfig_data_format_srca(11);copy_init(11);copy_tile(11,col,1);
                    sub_binary_tile_init();sub_binary_tile(1,2,1);exp_tile_init();exp_tile(1);
                    add_binary_tile_init();add_binary_tile(0,1,0);
                }
                sfpu_reduce_init<PoolType::SUM,DataFormat::Float32,true>();
                sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW,true>(0);
                fill_tile_init();fill_tile(1,1.0f/p.n);
                mul_binary_tile_init();mul_binary_tile(0,1,0);
                rsqrt_tile_init();rsqrt_tile(0);
                mul_binary_tile_init();mul_binary_tile(0,0,0);
                fill_tile_init();fill_tile(1,1.0f/p.n);
                mul_binary_tile_init();mul_binary_tile(0,1,0);
                tile_regs_commit();tile_regs_wait();
                inverse.reserve_back(1);pack_reconfig_data_format(13);pack_tile<true>(0,13);inverse.push_back(1);
                tile_regs_release();inverse.wait_front(1);
            } else {
                tile_regs_acquire();
                reconfig_data_format_srca(9);copy_init(9);copy_tile(9,0,0);
                reconfig_data_format_srca(10);copy_init(10);copy_tile(10,0,1);
                mul_binary_tile_init();mul_binary_tile(0,1,0);
                for (uint32_t col=1;col<columns;++col) {
                    reconfig_data_format_srca(9);copy_init(9);copy_tile(9,col,1);
                    reconfig_data_format_srca(10);copy_init(10);copy_tile(10,col,2);
                    mul_binary_tile_init();mul_binary_tile(1,2,1);
                    add_binary_tile_init();add_binary_tile(0,1,0);
                }
                sfpu_reduce_init<PoolType::SUM,DataFormat::Float32,true>();
                sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW,true>(0);
                tile_regs_commit();tile_regs_wait();
                maximum.reserve_back(1);pack_reconfig_data_format(12);pack_tile<true>(0,12);maximum.push_back(1);
                tile_regs_release();maximum.wait_front(1);
            }
            soft_out.reserve_back(columns);
            for (uint32_t col=0;col<columns;++col) {
                tile_regs_acquire();
                reconfig_data_format_srca(12);unary_bcast_init<BroadcastType::COL>(12);unary_bcast<BroadcastType::COL>(12,0,0);
                reconfig_data_format_srca(p.op==1?11:10);copy_init(p.op==1?11:10);copy_tile(p.op==1?11:10,col,1);
                sub_binary_tile_init();sub_binary_tile(1,0,0);
                if constexpr (p.op==1) {
                    exp_tile_init();exp_tile(0);
                    reconfig_data_format_srca(13);unary_bcast_init<BroadcastType::COL>(13);unary_bcast<BroadcastType::COL>(13,0,1);
                    mul_binary_tile_init();mul_binary_tile(0,1,0);
                    reconfig_data_format_srca(10);copy_init(10);copy_tile(10,col,1);
                    mul_binary_tile_init();mul_binary_tile(0,1,0);
                } else {
                    reconfig_data_format_srca(9);copy_init(9);copy_tile(9,col,1);
                    mul_binary_tile_init();mul_binary_tile(1,0,0);
                    fill_tile_init();fill_tile(1,0.08838834764831845f);
                    mul_binary_tile_init();mul_binary_tile(0,1,0);
                }
                tile_regs_commit();tile_regs_wait();pack_reconfig_data_format(14);pack_tile<true>(0,14,col);
                tile_regs_release();
            }
            soft_out.push_back(columns);maximum.pop_front(1);
            if constexpr (p.op==1) {score.pop_front(columns);inverse.pop_front(1);}
            sx.pop_front(columns);sy.pop_front(columns);
        }
    }
    if constexpr (p.op==0 || p.op==3) {
        constexpr uint32_t tasks=p.op==0?p.heads*(p.n/32)*(p.m/8):p.heads*(p.m/32)*(p.n/32);
        const uint32_t local=core<tasks?(tasks-1-core)/cores+1:0;
        uint32_t pages=local;
        if constexpr (p.op==0) {
            constexpr uint32_t kt=p.k/32,chunk=kt<8?kt:8;
            pages*=((kt+chunk-1)/chunk)*chunk;
        }
        const uint32_t padding=(8-pages%8)%8;
        if (padding) {b.wait_front(padding);b.pop_front(padding);}
    }
    if constexpr (I+1<phases) compute_phase<I+1>();
}

void kernel_main() {
    init_sfpu(1,3);
    PACK((llk_pack_reconfig_l1_acc(false)));
    compute_phase<0>();
}
