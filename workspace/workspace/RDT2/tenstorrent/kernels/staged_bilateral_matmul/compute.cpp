#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/circular_buffer.h"

void split_components(uint32_t input_id,uint32_t first_part,bool transpose,uint32_t part_tile) {
    CircularBuffer input(input_id),initial(10);
    input.wait_front(1);initial.reserve_back(1);tile_regs_acquire();
    reconfig_data_format_srca(input_id);copy_init(input_id);copy_tile(input_id,0,0);
    if (transpose) {transpose_dest_init<true>(10);transpose_dest<true>(0);}
    tile_regs_commit();tile_regs_wait();pack_reconfig_data_format(10);pack_tile<true>(0,10);
    tile_regs_release();initial.push_back(1);input.pop_front(1);
    uint32_t current_id=10;
    for (uint32_t part=0;part<3;++part) {
        const uint32_t output_id=first_part+part;
        CircularBuffer current(current_id),output(output_id);
        current.wait_front(1);output.reserve_back(1);tile_regs_acquire();
        reconfig_data_format_srca(current_id);copy_init(current_id);copy_tile(current_id,0,0);
        typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
        typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
        tile_regs_commit();tile_regs_wait();pack_reconfig_data_format(output_id);pack_tile<true>(0,output_id);
        tile_regs_release();output.push_back(1);
        if (part<2) {
            const uint32_t next_id=current_id==10?11:10;
            CircularBuffer next(next_id);next.reserve_back(1);output.wait_front(part_tile+1);tile_regs_acquire();
            reconfig_data_format_srca(current_id);copy_init(current_id);copy_tile(current_id,0,0);
            reconfig_data_format_srca(output_id);copy_init(output_id);copy_tile(output_id,part_tile,1);
            sub_binary_tile_init();sub_binary_tile(0,1,0);
            tile_regs_commit();tile_regs_wait();pack_reconfig_data_format(next_id);pack_tile<true>(0,next_id);
            tile_regs_release();next.push_back(1);current.pop_front(1);current_id=next_id;
        } else current.pop_front(1);
    }
}

void coarse_components(uint32_t input_id,uint32_t first_part,uint32_t part_tile) {
    uint32_t current_id=input_id,current_tile=part_tile;
    for (uint32_t part=0;part<2;++part) {
        CircularBuffer current(current_id),packed(18),output(first_part+part);
        current.wait_front(current_tile+1);packed.reserve_back(1);tile_regs_acquire();
        reconfig_data_format_srca(current_id);copy_init(current_id);copy_tile(current_id,current_tile,0);
        tile_regs_commit();tile_regs_wait();pack_reconfig_data_format(18);pack_tile<true>(0,18);
        tile_regs_release();packed.push_back(1);
        packed.wait_front(1);output.reserve_back(1);tile_regs_acquire();
        reconfig_data_format_srca(18);copy_init(18);copy_tile(18,0,0);
        tile_regs_commit();tile_regs_wait();pack_reconfig_data_format(first_part+part);pack_tile<true>(0,first_part+part);
        tile_regs_release();output.push_back(1);packed.pop_front(1);
        const uint32_t next_id=part==0?19:first_part+2;
        CircularBuffer next(next_id);next.reserve_back(1);output.wait_front(part_tile+1);tile_regs_acquire();
        reconfig_data_format_srca(current_id);copy_init(current_id);copy_tile(current_id,current_tile,0);
        reconfig_data_format_srca(first_part+part);copy_init(first_part+part);copy_tile(first_part+part,part_tile,1);
        sub_binary_tile_init();sub_binary_tile(0,1,0);
        typecast_tile_init<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>();
        typecast_tile<uint32_t(DataFormat::Float32),uint32_t(DataFormat::Float16_b)>(0);
        tile_regs_commit();tile_regs_wait();pack_reconfig_data_format(next_id);pack_tile<true>(0,next_id);
        tile_regs_release();next.push_back(1);
        if (part) current.pop_front(1);
        current_id=next_id;current_tile=0;
    }
}

void kernel_main() {
    constexpr uint32_t mt=get_compile_time_arg_val(0),nt=get_compile_time_arg_val(1),kt=get_compile_time_arg_val(2);
    constexpr uint32_t tasks=get_compile_time_arg_val(3),cores=get_compile_time_arg_val(4);
    constexpr uint32_t bm=get_compile_time_arg_val(5),bn=get_compile_time_arg_val(6);
    constexpr bool ta=get_compile_time_arg_val(7),tb=get_compile_time_arg_val(8);
    constexpr uint32_t chunk=kt<8?kt:8,padded_kt=((kt+chunk-1)/chunk)*chunk;
    const uint32_t core=get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(2,5,9);
    PACK((llk_pack_reconfig_l1_acc(false)));
    for (uint32_t tile=core;tile<mt*kt;tile+=cores) {split_components(0,26,ta,0);coarse_components(26,29,0);}
    for (uint32_t tile=core;tile<kt*nt;tile+=cores) {split_components(1,26,tb,0);coarse_components(26,29,0);}
    CircularBuffer first(2),second(5),partial(8),sum(20);
    for (uint32_t task=core;task<tasks;task+=cores) {
        for (uint32_t term=0;term<14;++term) {
            for (uint32_t inner=0;inner<padded_kt;++inner) {
                first.wait_front(bm);second.wait_front(bn);
                for (uint32_t sr=0;sr<bm;sr+=2) for (uint32_t sc=0;sc<bn;sc+=2) {
                    const uint32_t mr=bm-sr<2?bm-sr:2,nc=bn-sc<2?bn-sc:2,outputs=mr*nc;
                    tile_regs_acquire();
                    if (inner==0) {fill_tile_init();for (uint32_t t=0;t<outputs;++t) fill_tile(t,0.0f);}
                    else {
                        partial.wait_front(outputs);reconfig_data_format_srca(8);copy_init(8);
                        for (uint32_t t=0;t<outputs;++t) copy_tile(8,t,t);
                        partial.pop_front(outputs);
                    }
                    reconfig_data_format_srca(5);reconfig_data_format_srcb(2);matmul_init(2,5);
                    for (uint32_t i=0;i<mr;++i) for (uint32_t j=0;j<nc;++j) matmul_tiles(2,5,sr+i,sc+j,i*nc+j);
                    const bool last=inner+1==padded_kt;
                    if (last && term) {
                        sum.wait_front(outputs);reconfig_data_format_srca(20);copy_init(20);
                        for (uint32_t t=0;t<outputs;++t) {copy_tile(20,t,4);add_binary_tile_init();add_binary_tile(t,4,t);}
                        sum.pop_front(outputs);
                    }
                    tile_regs_commit();tile_regs_wait();
                    const uint32_t destination=last?(term==13?9:20):8;CircularBuffer target(destination);
                    for (uint32_t t=0;t<outputs;++t) {
                        target.reserve_back(1);pack_reconfig_data_format(destination);pack_tile<true>(t,destination);target.push_back(1);
                    }
                    tile_regs_release();
                }
                first.pop_front(bm);second.pop_front(bn);
            }
        }
    }
}
