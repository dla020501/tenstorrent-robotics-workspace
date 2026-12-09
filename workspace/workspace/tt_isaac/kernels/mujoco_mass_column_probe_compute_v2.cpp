#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_binary_sfpu.h"
void kernel_main(){
 compute_kernel_hw_startup(0,1);copy_init(0);cb_wait_front(0,1);cb_wait_front(1,1);tile_regs_acquire();
 copy_tile(0,0,0);copy_init(1);copy_tile(1,0,1);sqrt_tile_init();sqrt_tile<false>(1);div_binary_tile_init();div_binary_tile(0,1,0);
 tile_regs_commit();tile_regs_wait();cb_reserve_back(2,1);pack_tile(0,2);cb_push_back(2,1);tile_regs_release();cb_pop_front(0,1);cb_pop_front(1,1);
}
