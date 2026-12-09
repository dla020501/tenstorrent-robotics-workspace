#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
inline void load(unsigned cb,unsigned tile,unsigned dst){copy_init(cb);copy_tile(cb,tile,dst);}
inline void add(unsigned a,unsigned b,unsigned dst){add_binary_tile_init();add_binary_tile(a,b,dst);}
inline void sub(unsigned a,unsigned b,unsigned dst){sub_binary_tile_init();sub_binary_tile(a,b,dst);}
inline void mul(unsigned a,unsigned b,unsigned dst){mul_binary_tile_init();mul_binary_tile(a,b,dst);}
inline void emit(unsigned cb){tile_regs_commit();tile_regs_wait();cb_reserve_back(cb,1);pack_tile(0,cb);cb_push_back(cb,1);tile_regs_release();}
void kernel_main(){compute_kernel_hw_startup(0,3);copy_init(0);cb_wait_front(0,22);
tile_regs_acquire();load(0,0,0);load(0,10,1);mul(0,1,0);
load(0,4,1);load(0,12,2);mul(1,2,1);add(0,1,0);
load(0,3,1);load(0,11,2);mul(1,2,1);add(0,1,0);
load(0,7,1);load(0,15,2);mul(1,2,1);load(0,8,2);load(0,14,3);mul(2,3,2);sub(1,2,1);add(0,1,0);emit(1);
tile_regs_acquire();load(0,3,0);load(0,10,1);mul(0,1,0);
load(0,5,1);load(0,12,2);mul(1,2,1);add(0,1,0);
load(0,1,1);load(0,11,2);mul(1,2,1);add(0,1,0);
load(0,8,1);load(0,13,2);mul(1,2,1);load(0,6,2);load(0,15,3);mul(2,3,2);sub(1,2,1);add(0,1,0);emit(1);
tile_regs_acquire();load(0,4,0);load(0,10,1);mul(0,1,0);
load(0,2,1);load(0,12,2);mul(1,2,1);add(0,1,0);
load(0,5,1);load(0,11,2);mul(1,2,1);add(0,1,0);
load(0,6,1);load(0,14,2);mul(1,2,1);load(0,7,2);load(0,13,3);mul(2,3,2);sub(1,2,1);add(0,1,0);emit(1);
tile_regs_acquire();load(0,9,0);load(0,13,1);mul(0,1,0);load(0,7,1);load(0,12,2);mul(1,2,1);load(0,8,2);load(0,11,3);mul(2,3,2);sub(1,2,1);sub(0,1,0);emit(1);
tile_regs_acquire();load(0,9,0);load(0,14,1);mul(0,1,0);load(0,8,1);load(0,10,2);mul(1,2,1);load(0,6,2);load(0,12,3);mul(2,3,2);sub(1,2,1);sub(0,1,0);emit(1);
tile_regs_acquire();load(0,9,0);load(0,15,1);mul(0,1,0);load(0,6,1);load(0,11,2);mul(1,2,1);load(0,7,2);load(0,10,3);mul(2,3,2);sub(1,2,1);sub(0,1,0);emit(1);
tile_regs_acquire();load(0,0,0);load(0,16,1);mul(0,1,0);
load(0,4,1);load(0,18,2);mul(1,2,1);add(0,1,0);
load(0,3,1);load(0,17,2);mul(1,2,1);add(0,1,0);
load(0,7,1);load(0,21,2);mul(1,2,1);load(0,8,2);load(0,20,3);mul(2,3,2);sub(1,2,1);add(0,1,0);emit(2);
tile_regs_acquire();load(0,3,0);load(0,16,1);mul(0,1,0);
load(0,5,1);load(0,18,2);mul(1,2,1);add(0,1,0);
load(0,1,1);load(0,17,2);mul(1,2,1);add(0,1,0);
load(0,8,1);load(0,19,2);mul(1,2,1);load(0,6,2);load(0,21,3);mul(2,3,2);sub(1,2,1);add(0,1,0);emit(2);
tile_regs_acquire();load(0,4,0);load(0,16,1);mul(0,1,0);
load(0,2,1);load(0,18,2);mul(1,2,1);add(0,1,0);
load(0,5,1);load(0,17,2);mul(1,2,1);add(0,1,0);
load(0,6,1);load(0,20,2);mul(1,2,1);load(0,7,2);load(0,19,3);mul(2,3,2);sub(1,2,1);add(0,1,0);emit(2);
tile_regs_acquire();load(0,9,0);load(0,19,1);mul(0,1,0);load(0,7,1);load(0,18,2);mul(1,2,1);load(0,8,2);load(0,17,3);mul(2,3,2);sub(1,2,1);sub(0,1,0);emit(2);
tile_regs_acquire();load(0,9,0);load(0,20,1);mul(0,1,0);load(0,8,1);load(0,16,2);mul(1,2,1);load(0,6,2);load(0,18,3);mul(2,3,2);sub(1,2,1);sub(0,1,0);emit(2);
tile_regs_acquire();load(0,9,0);load(0,21,1);mul(0,1,0);load(0,6,1);load(0,17,2);mul(1,2,1);load(0,7,2);load(0,16,3);mul(2,3,2);sub(1,2,1);sub(0,1,0);emit(2);
cb_wait_front(1,6);cb_wait_front(2,6);
tile_regs_acquire();load(0,11,0);load(1,2,1);mul(0,1,0);load(0,12,1);load(1,1,2);mul(1,2,1);sub(0,1,0);
load(0,14,1);load(1,5,2);mul(1,2,1);load(0,15,2);load(1,4,3);mul(2,3,2);sub(1,2,1);add(0,1,0);load(2,0,1);add(1,0,0);emit(3);
tile_regs_acquire();load(0,12,0);load(1,0,1);mul(0,1,0);load(0,10,1);load(1,2,2);mul(1,2,1);sub(0,1,0);
load(0,15,1);load(1,3,2);mul(1,2,1);load(0,13,2);load(1,5,3);mul(2,3,2);sub(1,2,1);add(0,1,0);load(2,1,1);add(1,0,0);emit(3);
tile_regs_acquire();load(0,10,0);load(1,1,1);mul(0,1,0);load(0,11,1);load(1,0,2);mul(1,2,1);sub(0,1,0);
load(0,13,1);load(1,4,2);mul(1,2,1);load(0,14,2);load(1,3,3);mul(2,3,2);sub(1,2,1);add(0,1,0);load(2,2,1);add(1,0,0);emit(3);
tile_regs_acquire();load(0,11,0);load(1,5,1);mul(0,1,0);load(0,12,1);load(1,4,2);mul(1,2,1);sub(0,1,0);load(2,3,1);add(1,0,0);emit(3);
tile_regs_acquire();load(0,12,0);load(1,3,1);mul(0,1,0);load(0,10,1);load(1,5,2);mul(1,2,1);sub(0,1,0);load(2,4,1);add(1,0,0);emit(3);
tile_regs_acquire();load(0,10,0);load(1,4,1);mul(0,1,0);load(0,11,1);load(1,3,2);mul(1,2,1);sub(0,1,0);load(2,5,1);add(1,0,0);emit(3);
cb_pop_front(0,22);cb_pop_front(1,6);cb_pop_front(2,6);}
