#include "api/compute/compute_kernel_api.h"
#include "api/compile_time_args.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t cores=get_ct_arg<0>(),core=get_arg_val<uint32_t>(0);
    const uint32_t count=get_common_arg_val<uint32_t>(0),mode=get_common_arg_val<uint32_t>(1),scale=get_common_arg_val<uint32_t>(2);
    CircularBuffer metadata(5),old(2),output(3);
    init_sfpu(1,3);PACK((llk_pack_reconfig_l1_acc(false)));
    for (uint32_t p=0;p<count;++p) {
        metadata.wait_front(1);
        const uint32_t tiles=metadata.read_tile_value(0,2),input_cb=metadata.read_tile_value(0,3)?0:1;
        dummy_unpack(5);metadata.pop_front(1);
        CircularBuffer input(input_cb);
        for (uint32_t tile=core;tile<tiles;tile+=cores) {
            input.wait_front(1);if (mode==1) old.wait_front(1);
            tile_regs_acquire();reconfig_data_format_srca(input_cb);copy_init(input_cb);copy_tile(input_cb,0,0);
            if (mode==1) {
                reconfig_data_format_srca(2);copy_init(2);copy_tile(2,0,1);
                add_binary_tile_init();add_binary_tile(1,0,0);
            } else if (mode==2) {mul_unary_tile(0,scale);}
            tile_regs_commit();tile_regs_wait();
            output.reserve_back(1);pack_reconfig_data_format(3);pack_tile<true>(0,3);output.push_back(1);
            tile_regs_release();input.pop_front(1);if (mode==1) old.pop_front(1);
        }
    }
}
