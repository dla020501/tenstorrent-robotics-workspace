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
    constexpr uint32_t kt=get_compile_time_arg_val(2),tasks=get_compile_time_arg_val(3),cores=get_compile_time_arg_val(4);
    constexpr uint32_t bm=get_compile_time_arg_val(5),bn=get_compile_time_arg_val(6),outputs=bm*bn;
    constexpr bool ta=get_compile_time_arg_val(7),tb=get_compile_time_arg_val(8);
    constexpr uint32_t left[14]={4,3,2,3,2,14,13,14,12,13,14,12,13,12};
    constexpr uint32_t right[14]={5,6,7,5,6,17,17,16,17,16,15,16,15,15};
    compute_kernel_hw_startup<SrcOrder::Reverse>(2,5,9);
    PACK((llk_pack_reconfig_l1_acc(false)));
    CircularBuffer accumulated(8),output(9),sum(20);
    for (uint32_t task=get_arg_val<uint32_t>(0);task<tasks;task+=cores) {
        for (uint32_t inner=0;inner<kt;++inner) {
            for (uint32_t tile=0;tile<bm;++tile) split_components(0,2,ta,tile);
            for (uint32_t tile=0;tile<bn;++tile) split_components(1,5,tb,tile);
            for (uint32_t tile=0;tile<bm;++tile) coarse_components(2,12,tile);
            for (uint32_t tile=0;tile<bn;++tile) coarse_components(5,15,tile);
            const bool last=inner+1==kt;
            bool sum_initialized=false;
            // Preserve each complete-K component product separately, then add
            // small-to-large with SFPU FP32 instead of interleaving corrections
            // into a large running matrix-engine partial sum.
            for (uint32_t term=0;term<14;++term) {
                tile_regs_acquire();
                if (inner==0) {fill_tile_init();for (uint32_t tile=0;tile<outputs;++tile) fill_tile(tile,0.0f);}
                else {
                    accumulated.wait_front(outputs);reconfig_data_format_srca(8);copy_init(8);
                    for (uint32_t tile=0;tile<outputs;++tile) copy_tile(8,tile,tile);
                    accumulated.pop_front(outputs);
                }
                reconfig_data_format_srca(right[term]);reconfig_data_format_srcb(left[term]);matmul_init(left[term],right[term]);
                for (uint32_t i=0;i<bm;++i) for (uint32_t j=0;j<bn;++j)
                    matmul_tiles(left[term],right[term],i,j,i*bn+j);
                if (last && sum_initialized) {
                    sum.wait_front(outputs);reconfig_data_format_srca(20);copy_init(20);
                    for (uint32_t tile=0;tile<outputs;++tile) {
                        copy_tile(20,tile,4);add_binary_tile_init();add_binary_tile(tile,4,tile);
                    }
                    sum.pop_front(outputs);
                }
                tile_regs_commit();tile_regs_wait();
                const uint32_t destination=last?(term==13?9:20):8;
                CircularBuffer target(destination);
                for (uint32_t tile=0;tile<outputs;++tile) {
                    target.reserve_back(1);pack_reconfig_data_format(destination);pack_tile<true>(tile,destination);target.push_back(1);
                }
                tile_regs_release();
                if (last) sum_initialized=true;
            }
            for (uint32_t index=2;index<8;++index) {CircularBuffer part(index);part.pop_front(index<5?bm:bn);}
            for (uint32_t index=12;index<18;++index) {CircularBuffer part(index);part.pop_front(index<15?bm:bn);}
        }
    }
}
