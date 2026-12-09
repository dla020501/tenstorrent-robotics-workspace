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

void kernel_main() {
    constexpr uint32_t inner_tiles=get_compile_time_arg_val(0),tasks=get_compile_time_arg_val(3),cores=get_compile_time_arg_val(4);
    constexpr uint32_t block=get_compile_time_arg_val(6),outputs=block*block;
    compute_kernel_hw_startup<SrcOrder::Reverse>(2,5,9);
    PACK((llk_pack_reconfig_l1_acc(false)));
    CircularBuffer accumulated(8),output(9);
    for (uint32_t task=get_arg_val<uint32_t>(0);task<tasks;task+=cores) {
        for (uint32_t inner=0;inner<inner_tiles;++inner) {
            for (uint32_t tile=0;tile<block;++tile) split_components(0,2,true,tile);
            for (uint32_t tile=0;tile<block;++tile) split_components(1,5,false,tile);
            for (uint32_t index=2;index<8;++index) {CircularBuffer part(index);part.wait_front(block);}
            tile_regs_acquire();
            if (inner==0) {fill_tile_init();for (uint32_t tile=0;tile<outputs;++tile) fill_tile(tile,0.0f);}
            else {
                accumulated.wait_front(outputs);reconfig_data_format_srca(8);copy_init(8);
                for (uint32_t tile=0;tile<outputs;++tile) copy_tile(8,tile,tile);
                accumulated.pop_front(outputs);
            }
            reconfig_data_format_srca(5);reconfig_data_format_srcb(2);matmul_init(2,5);
            for (uint32_t n=0;n<block;++n) for (uint32_t k=0;k<block;++k) {
                const uint32_t destination=n*block+k;
                matmul_tiles(4,5,n,k,destination);matmul_tiles(3,6,n,k,destination);matmul_tiles(2,7,n,k,destination);
                matmul_tiles(3,5,n,k,destination);matmul_tiles(2,6,n,k,destination);matmul_tiles(2,5,n,k,destination);
            }
            tile_regs_commit();tile_regs_wait();
            for (uint32_t tile=0;tile<outputs;++tile) {
                if (inner+1==inner_tiles) {
                    output.reserve_back(1);pack_reconfig_data_format(9);pack_tile<true>(tile,9);output.push_back(1);
                } else {
                    accumulated.reserve_back(1);pack_reconfig_data_format(8);pack_tile<true>(tile,8);accumulated.push_back(1);
                }
            }
            tile_regs_release();
            for (uint32_t index=2;index<8;++index) {CircularBuffer part(index);part.pop_front(block);}
        }
    }
}
