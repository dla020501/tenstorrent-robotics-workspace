#include "api/compute/compute_kernel_api.h"
#include "resident_program_phase.hpp"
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

__attribute__((optimize("O2,ipa-cp-clone"))) void compute_phase(const ResidentPhase& p) {
    const uint32_t cores=get_ct_arg<0>();
    const uint32_t core=get_arg_val<uint32_t>(0);
    const bool native=p.op==0 || p.op==9 || p.op==10 || p.op==11 || p.op==13 || p.op==14;
    const uint32_t ca=native && p.af?20:0,cb=native && p.bf?21:1;
    const uint32_t oc=p.cast?8:3,cx=(p.op==7 || p.op==8 || p.op==12) && p.af?22:9,
                   cy=(p.op==7 || p.op==8) && p.bf?23:10;
    const uint32_t cs=p.cast?17:24,cds=p.cast?18:25,cdu=p.cast?19:26;
    CircularBuffer a(ca),b(cb),seed(2),linear_out(3),accumulator(4),bfout(oc),sx(cx),sy(cy),score(11),maximum(12),inverse(13),soft_out(14),silu(cs),dsilu(cds),du(cdu);
    if (p.op==0) {
        const uint32_t kt=p.k/32,nt=p.n/32,slices=(p.m+7)/8,chunk=kt<8?kt:8;
        for (uint32_t task=core;task<p.heads*nt*slices;task+=cores) {
            const uint32_t first=(task%slices)*8,rows=p.m-first<8?p.m-first:8;
            for (uint32_t k0=0;k0<kt;k0+=chunk) {
                b.wait_front(chunk);
                const bool last=k0+chunk>=kt;
                for (uint32_t row=0;row<rows;++row) {
                    tile_regs_acquire();
                    for (uint32_t k=0;k<chunk;++k) {
                        a.wait_front(1);
                        reconfig_data_format_srca(cb);copy_init(cb);copy_tile(cb,k,1);
                        if (p.tb) {transpose_dest_init<true>(3);transpose_dest<true>(1);}
                        reconfig_data_format_srca(ca);
                        // BF16 ROW broadcast uses the SrcB datacopy path;
                        // the preceding FP32 opcode may have configured SrcB.
                        if (p.af) reconfig_data_format_srcb(ca);
                        unary_bcast_init<BroadcastType::ROW>(ca);unary_bcast<BroadcastType::ROW>(ca,0,2);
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
                        if (p.cast==1) {
                            typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
                            typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
                        }
                    }
                    tile_regs_commit();tile_regs_wait();
                    if (last) {
                        if (p.cast) {
                            bfout.reserve_back(1);pack_reconfig_data_format(oc);pack_tile<true>(0,oc);bfout.push_back(1);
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
    } else if (p.op==7 || p.op==8) {
        const uint32_t columns=p.n/32;
        reconfig_data_format_srca(cx);reconfig_data_format_srcb(cx);
        CircularBuffer correction(5);
        for (uint32_t row=core;row<p.heads*(p.m/32);row+=cores) {
            sx.wait_front(columns);
            if (p.op==8) sy.wait_front(columns);
            tile_regs_acquire();
            for (uint32_t col=0;col<columns;++col) {
                reconfig_data_format_srca(cx);copy_init(cx);copy_tile(cx,col,1);
                mul_binary_tile_init();mul_binary_tile(1,1,col==0?0:1);
                if (col!=0) {add_binary_tile_init();add_binary_tile(0,1,0);}
            }
            sfpu_reduce_init<PoolType::SUM,DataFormat::Float32,true>();
            sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW,true>(0);
            fill_tile_init();fill_tile(1,1.0f/p.n);
            mul_binary_tile_init();mul_binary_tile(0,1,0);
            union {uint32_t bits;float value;} epsilon;
            epsilon.bits=p.k;
            fill_tile_init();fill_tile(1,p.k?epsilon.value:1.0e-5f);
            add_binary_tile_init();add_binary_tile(0,1,0);
            rsqrt_tile_init();rsqrt_tile(0);
            tile_regs_commit();tile_regs_wait();
            inverse.reserve_back(1);pack_reconfig_data_format(13);pack_tile<true>(0,13);inverse.push_back(1);
            tile_regs_release();inverse.wait_front(1);
            if (p.op==8) {
                tile_regs_acquire();
                for (uint32_t col=0;col<columns;++col) {
                    reconfig_data_format_srca(cx);copy_init(cx);copy_tile(cx,col,1);
                    copy_init(cy);copy_tile(cy,col,2);
                    mul_binary_tile_init();mul_binary_tile(1,2,col==0?0:1);
                    if (col!=0) {add_binary_tile_init();add_binary_tile(0,1,0);}
                }
                sfpu_reduce_init<PoolType::SUM,DataFormat::Float32,true>();
                sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW,true>(0);
                fill_tile_init();fill_tile(1,1.0f/p.n);
                mul_binary_tile_init();mul_binary_tile(0,1,0);
                reconfig_data_format_srca(13);copy_init(13);copy_tile(13,0,1);
                mul_binary_tile_init();mul_binary_tile(1,1,1);mul_binary_tile(1,0,0);
                tile_regs_commit();tile_regs_wait();
                correction.reserve_back(1);pack_reconfig_data_format(5);pack_tile<true>(0,5);correction.push_back(1);
                tile_regs_release();correction.wait_front(1);
            }
            for (uint32_t col=0;col<columns;++col) {
                tile_regs_acquire();
                reconfig_data_format_srca(cx);copy_init(cx);copy_tile(cx,col,0);
                if (p.op==8) {

                    reconfig_data_format_srca(5);reconfig_data_format_srcb(5);
                    unary_bcast_init<BroadcastType::COL>(5);unary_bcast<BroadcastType::COL>(5,0,1);
                    mul_binary_tile_init();mul_binary_tile(0,1,0);
                    reconfig_data_format_srca(cy);copy_init(cy);copy_tile(cy,col,1);
                    sub_binary_tile_init();sub_binary_tile(1,0,0);
                }

                reconfig_data_format_srca(13);reconfig_data_format_srcb(13);
                unary_bcast_init<BroadcastType::COL>(13);unary_bcast<BroadcastType::COL>(13,0,1);
                mul_binary_tile_init();mul_binary_tile(1,0,0);
                if (p.cast==1) {
                    typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
                    typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
                }
                tile_regs_commit();tile_regs_wait();
                bfout.reserve_back(1);pack_reconfig_data_format(oc);pack_tile<true>(0,oc);bfout.push_back(1);
                tile_regs_release();
            }
            inverse.pop_front(1);sx.pop_front(columns);
            if (p.op==8) {correction.pop_front(1);sy.pop_front(columns);}
        }
    } else if (p.op==12) {
        const uint32_t rows=p.heads*(p.m/32);
        for (uint32_t col=core;col<p.n/32;col+=cores) {
            sx.wait_front(rows);tile_regs_acquire();
            reconfig_data_format_srca(cx);copy_init(cx);copy_tile(cx,0,0);
            for (uint32_t row=1;row<rows;++row) {
                copy_init(cx);copy_tile(cx,row,1);
                add_binary_tile_init();add_binary_tile(0,1,0);
            }
            sfpu_reduce_init<PoolType::SUM,DataFormat::Float32,true>();
            sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_COL,true>(0);
            if (p.cast==1) {
                typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
                typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
            }
            tile_regs_commit();tile_regs_wait();
            bfout.reserve_back(1);pack_reconfig_data_format(oc);pack_tile<true>(0,oc);bfout.push_back(1);
            tile_regs_release();sx.pop_front(rows);
        }
    } else if (p.op==13) {
        for (uint32_t tile=core;tile<p.heads*(p.m/32)*(p.n/32);tile+=cores) {
            a.wait_front(1);tile_regs_acquire();
            reconfig_data_format_srca(ca);copy_init(ca);copy_tile(ca,0,0);
            if (p.cast==1) {
                typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
                typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
            }
            tile_regs_commit();tile_regs_wait();
            bfout.reserve_back(1);pack_reconfig_data_format(oc);pack_tile<true>(0,oc);bfout.push_back(1);
            tile_regs_release();a.pop_front(1);
        }
    } else if (p.op==3 || p.op==6 || p.op==9 || p.op==10 || p.op==11 || p.op==14) {
        for (uint32_t tile=core;tile<p.heads*(p.m/32)*(p.n/32);tile+=cores) {
            a.wait_front(1);b.wait_front(1);
            tile_regs_acquire();
            reconfig_data_format_srca(ca);copy_init(ca);copy_tile(ca,0,0);
            if (p.op==9 || p.op==10) {
                reconfig_data_format_srca(cb);reconfig_data_format_srcb(cb);
                unary_bcast_init<BroadcastType::ROW>(cb);unary_bcast<BroadcastType::ROW>(cb,0,1);
            } else if (p.op==11) {fill_tile_init();fill_tile(1,1.0f);}
            else {reconfig_data_format_srca(cb);copy_init(cb);copy_tile(cb,0,1);}
            if (p.op==9 || p.op==14) {mul_binary_tile_init();mul_binary_tile(0,1,0);}
            else {add_binary_tile_init();add_binary_tile(0,1,0);}
            if (p.cast==1) {
                typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
                typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
            }
            tile_regs_commit();tile_regs_wait();
            bfout.reserve_back(1);pack_reconfig_data_format(oc);pack_tile<true>(0,oc);bfout.push_back(1);
            tile_regs_release();a.pop_front(1);b.pop_front(1);
        }
    } else if (p.op==4 || p.op==5) {
        for (uint32_t tile=core;tile<p.heads*(p.m/32)*(p.n/32);tile+=cores) {
            a.wait_front(1);b.wait_front(1);
            if (p.op==5) seed.wait_front(1);
            tile_regs_acquire();
            reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,0);
            sigmoid_tile_init();sigmoid_tile(0);
            reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,1);
            mul_binary_tile_init();mul_binary_tile(1,0,0);
            if (p.op==5) {
                reconfig_data_format_srca(2);copy_init(2);copy_tile(2,0,1);
                reconfig_data_format_srca(1);copy_init(1);copy_tile(1,0,2);
                mul_binary_tile_init();mul_binary_tile(1,2,1);
                if (p.cast) {
                    typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
                    typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(1);
                }
            }
            tile_regs_commit();tile_regs_wait();
            silu.reserve_back(1);pack_reconfig_data_format(cs);pack_tile<true>(0,cs);silu.push_back(1);
            if (p.op==5) {dsilu.reserve_back(1);pack_reconfig_data_format(cds);pack_tile<true>(1,cds);dsilu.push_back(1);}
            tile_regs_release();silu.wait_front(1);
            if (p.op==5) dsilu.wait_front(1);
            tile_regs_acquire();
            reconfig_data_format_srca(cs);copy_init(cs);copy_tile(cs,0,0);
            reconfig_data_format_srca(p.op==5?2:1);copy_init(p.op==5?2:1);copy_tile(p.op==5?2:1,0,1);
            mul_binary_tile_init();mul_binary_tile(0,1,0);
            if (p.cast) {
                typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
                typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
            }
            if (p.op==5) {
                reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,2);
                sigmoid_tile_init();sigmoid_tile(2);
                reconfig_data_format_srca(cds);copy_init(cds);copy_tile(cds,0,3);
                mul_binary_tile_init();mul_binary_tile(3,2,3);
                fill_tile_init();fill_tile(4,1.0f);
                sub_binary_tile_init();sub_binary_tile(4,2,2);
                reconfig_data_format_srca(0);copy_init(0);copy_tile(0,0,1);
                mul_binary_tile_init();mul_binary_tile(1,2,2);
                add_binary_tile_init();add_binary_tile(4,2,2);
                mul_binary_tile_init();mul_binary_tile(3,2,2);
            }
            tile_regs_commit();tile_regs_wait();
            bfout.reserve_back(1);pack_reconfig_data_format(oc);pack_tile<true>(p.op==5?2:0,oc);bfout.push_back(1);
            if (p.op==5) {du.reserve_back(1);pack_reconfig_data_format(cdu);pack_tile<true>(0,cdu);du.push_back(1);}
            tile_regs_release();silu.pop_front(1);
            if (p.op==5) {dsilu.pop_front(1);seed.pop_front(1);}
            a.pop_front(1);b.pop_front(1);
        }
    } else {
        const uint32_t columns=p.n/32;
        for (uint32_t head=core;head<p.heads;head+=cores) {
            sx.wait_front(columns);sy.wait_front(columns);
            if (p.op==1) {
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
                if (p.op==1) {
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
            if (p.op==1) {score.pop_front(columns);inverse.pop_front(1);}
            sx.pop_front(columns);sy.pop_front(columns);
        }
    }
    if (p.op==1 || p.op==2 || p.op==7 || p.op==8 || p.op==12) {
        const uint32_t capacity=get_ct_arg<1>();
        const uint32_t chunk=p.op==12?p.heads*(p.m/32):p.n/32;
        const uint32_t tasks=p.op==12?p.n/32:(p.op==7 || p.op==8)?p.heads*(p.m/32):p.heads;
        const uint32_t local=core<tasks?(tasks-1-core)/cores+1:0;
        const uint32_t padding=(capacity-(local*chunk)%capacity)%capacity;
        if (padding) {
            sx.wait_front(padding);sx.pop_front(padding);
            if (p.op==1 || p.op==2 || p.op==8) {sy.wait_front(padding);sy.pop_front(padding);}
            if (p.op==1) {score.reserve_back(padding);score.push_back(padding);score.wait_front(padding);score.pop_front(padding);}
            if (p.op==1 || p.op==2) {soft_out.reserve_back(padding);soft_out.push_back(padding);}
        }
    }
    if (p.op==0 || (p.op>=3 && p.op!=7 && p.op!=8 && p.op!=12 && p.op!=13)) {
        const uint32_t tasks=p.op==0?p.heads*(p.n/32)*((p.m+7)/8):p.heads*(p.m/32)*(p.n/32);
        const uint32_t local=core<tasks?(tasks-1-core)/cores+1:0;
        uint32_t pages=local;
        if (p.op==0) {
            const uint32_t kt=p.k/32,chunk=kt<8?kt:8;
            pages*=((kt+chunk-1)/chunk)*chunk;
        }
        const uint32_t padding=(8-pages%8)%8;
        if (padding) {b.wait_front(padding);b.pop_front(padding);}
    }
}

void kernel_main() {
    init_sfpu(1,3);
    PACK((llk_pack_reconfig_l1_acc(false)));
    const uint32_t phases=get_common_arg_val<uint32_t>(0);
    CircularBuffer metadata(15);
    for (uint32_t phase=0;phase<phases;++phase) {
        metadata.wait_front(1);
        uint32_t words[20];
        for (uint32_t i=0;i<20;++i) words[i]=metadata.read_tile_value(0,i);
        dummy_unpack(15);
        metadata.pop_front(1);
        compute_phase(resident_phase(words));
    }
}
