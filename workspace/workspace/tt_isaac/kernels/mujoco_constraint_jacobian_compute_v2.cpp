#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
inline void load(unsigned tile,unsigned dst){
 if(tile<6){unary_bcast_init<BroadcastType::ROW>(0);unary_bcast<BroadcastType::ROW>(0,tile,dst);unary_bcast_uninit<BroadcastType::ROW>(0);}
 else if(tile<15||(tile>=17&&tile<=20)){unary_bcast_init<BroadcastType::COL>(0);unary_bcast<BroadcastType::COL>(0,tile,dst);unary_bcast_uninit<BroadcastType::COL>(0);}
 else{copy_init(0);copy_tile(0,tile,dst);}
}
inline void add(unsigned a,unsigned b,unsigned dst){add_binary_tile_init();add_binary_tile(a,b,dst);}
inline void sub(unsigned a,unsigned b,unsigned dst){sub_binary_tile_init();sub_binary_tile(a,b,dst);}
inline void mul(unsigned a,unsigned b,unsigned dst){mul_binary_tile_init();mul_binary_tile(a,b,dst);}
void kernel_main(){compute_kernel_hw_startup(0,2);copy_init(0);
for(unsigned tile=0;tile<3;tile++){
 cb_wait_front(0,22);
tile_regs_acquire();
load(8,2);load(11,3);sub(2,3,2);load(1,3);mul(3,2,2);
load(7,3);load(10,4);sub(3,4,3);load(2,4);mul(4,3,3);sub(2,3,2);
load(3,3);add(3,2,2);load(15,3);mul(2,3,0);
load(8,2);load(14,3);sub(2,3,2);load(1,3);mul(3,2,2);
load(7,3);load(13,4);sub(3,4,3);load(2,4);mul(4,3,3);sub(2,3,2);
load(3,3);add(3,2,2);load(16,3);mul(2,3,1);
sub(1,0,0);load(17,1);mul(1,0,0);tile_regs_commit();tile_regs_wait();cb_reserve_back(1,1);pack_tile(0,1);cb_push_back(1,1);tile_regs_release();
tile_regs_acquire();
load(6,2);load(9,3);sub(2,3,2);load(2,3);mul(3,2,2);
load(8,3);load(11,4);sub(3,4,3);load(0,4);mul(4,3,3);sub(2,3,2);
load(4,3);add(3,2,2);load(15,3);mul(2,3,0);
load(6,2);load(12,3);sub(2,3,2);load(2,3);mul(3,2,2);
load(8,3);load(14,4);sub(3,4,3);load(0,4);mul(4,3,3);sub(2,3,2);
load(4,3);add(3,2,2);load(16,3);mul(2,3,1);
sub(1,0,0);load(18,1);mul(1,0,0);tile_regs_commit();tile_regs_wait();cb_reserve_back(1,1);pack_tile(0,1);cb_push_back(1,1);tile_regs_release();
tile_regs_acquire();
load(7,2);load(10,3);sub(2,3,2);load(0,3);mul(3,2,2);
load(6,3);load(9,4);sub(3,4,3);load(1,4);mul(4,3,3);sub(2,3,2);
load(5,3);add(3,2,2);load(15,3);mul(2,3,0);
load(7,2);load(13,3);sub(2,3,2);load(0,3);mul(3,2,2);
load(6,3);load(12,4);sub(3,4,3);load(1,4);mul(4,3,3);sub(2,3,2);
load(5,3);add(3,2,2);load(16,3);mul(2,3,1);
sub(1,0,0);load(19,1);mul(1,0,0);tile_regs_commit();tile_regs_wait();cb_reserve_back(1,1);pack_tile(0,1);cb_push_back(1,1);tile_regs_release();
cb_wait_front(1,3);tile_regs_acquire();copy_init(1);copy_tile(1,0,0);copy_tile(1,2,1);add(0,1,0);copy_init(1);copy_tile(1,1,1);
// Add +0 with a cleared destination tile, retaining original reduction order.
load(21,2);add(1,2,1);add(0,1,0);load(20,1);mul(0,1,0);
tile_regs_commit();tile_regs_wait();cb_reserve_back(2,1);pack_tile(0,2);cb_push_back(2,1);tile_regs_release();cb_pop_front(1,3);cb_pop_front(0,22);
}
}
