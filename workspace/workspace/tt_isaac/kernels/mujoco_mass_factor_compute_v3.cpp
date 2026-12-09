#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_binary_sfpu.h"
inline void emit(){tile_regs_commit();tile_regs_wait();cb_reserve_back(1,1);pack_tile(0,1);cb_push_back(1,1);tile_regs_release();cb_pop_front(0,3);}
void kernel_main(){compute_kernel_hw_startup(0,0);copy_init(0);
 for(unsigned pivot=0;pivot<54;pivot++){
  cb_wait_front(0,3);tile_regs_acquire();copy_init(0);copy_tile(0,0,0);copy_tile(0,1,1);sqrt_tile_init();sqrt_tile<false>(1);div_binary_tile_init();div_binary_tile(0,1,0);emit();
  if(pivot==53)break;
  for(unsigned tile=0;tile<4;tile++){
   cb_wait_front(0,3);tile_regs_acquire();copy_init(0);copy_tile(0,0,0);
   unary_bcast_init<BroadcastType::COL>(0);unary_bcast<BroadcastType::COL>(0,1,1);unary_bcast_uninit<BroadcastType::COL>(0);
   unary_bcast_init<BroadcastType::ROW>(0);unary_bcast<BroadcastType::ROW>(0,2,2);unary_bcast_uninit<BroadcastType::ROW>(0);
   mul_binary_tile_init();mul_binary_tile(1,2,1);sub_binary_tile_init();sub_binary_tile(0,1,0);emit();
  }
 }
}
