#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
inline void load(unsigned tile,unsigned dst){copy_init(0);copy_tile(0,tile,dst);}
inline void add(unsigned a,unsigned b,unsigned dst){add_binary_tile_init();add_binary_tile(a,b,dst);}
inline void mul(unsigned a,unsigned b,unsigned dst){mul_binary_tile_init();mul_binary_tile(a,b,dst);}
inline void emit(){tile_regs_commit();tile_regs_wait();cb_reserve_back(1,1);pack_tile(0,1);cb_push_back(1,1);tile_regs_release();}
void kernel_main(){compute_kernel_hw_startup(0,1);copy_init(0);cb_wait_front(0,26);
tile_regs_acquire();load(25,0);load(25,1);
load(3,2);load(0,3);mul(2,3,2);load(3,3);mul(2,3,2);add(0,2,0);
load(12,2);load(12,3);mul(2,3,2);add(1,2,1);
load(4,2);load(1,3);mul(2,3,2);load(4,3);mul(2,3,2);add(0,2,0);
load(15,2);load(15,3);mul(2,3,2);add(1,2,1);
load(5,2);load(2,3);mul(2,3,2);load(5,3);mul(2,3,2);add(0,2,0);
load(18,2);load(18,3);mul(2,3,2);add(1,2,1);
load(21,2);mul(1,2,1);add(0,1,0);load(25,1);add(0,1,0);emit();
tile_regs_acquire();load(25,0);load(25,1);
load(6,2);load(0,3);mul(2,3,2);load(6,3);mul(2,3,2);add(0,2,0);
load(13,2);load(13,3);mul(2,3,2);add(1,2,1);
load(7,2);load(1,3);mul(2,3,2);load(7,3);mul(2,3,2);add(0,2,0);
load(16,2);load(16,3);mul(2,3,2);add(1,2,1);
load(8,2);load(2,3);mul(2,3,2);load(8,3);mul(2,3,2);add(0,2,0);
load(19,2);load(19,3);mul(2,3,2);add(1,2,1);
load(21,2);mul(1,2,1);add(0,1,0);load(25,1);add(0,1,0);emit();
tile_regs_acquire();load(25,0);load(25,1);
load(9,2);load(0,3);mul(2,3,2);load(9,3);mul(2,3,2);add(0,2,0);
load(14,2);load(14,3);mul(2,3,2);add(1,2,1);
load(10,2);load(1,3);mul(2,3,2);load(10,3);mul(2,3,2);add(0,2,0);
load(17,2);load(17,3);mul(2,3,2);add(1,2,1);
load(11,2);load(2,3);mul(2,3,2);load(11,3);mul(2,3,2);add(0,2,0);
load(20,2);load(20,3);mul(2,3,2);add(1,2,1);
load(21,2);mul(1,2,1);add(0,1,0);load(25,1);add(0,1,0);emit();
tile_regs_acquire();load(25,0);load(25,1);
load(3,2);load(0,3);mul(2,3,2);load(6,3);mul(2,3,2);add(0,2,0);
load(12,2);load(13,3);mul(2,3,2);add(1,2,1);
load(4,2);load(1,3);mul(2,3,2);load(7,3);mul(2,3,2);add(0,2,0);
load(15,2);load(16,3);mul(2,3,2);add(1,2,1);
load(5,2);load(2,3);mul(2,3,2);load(8,3);mul(2,3,2);add(0,2,0);
load(18,2);load(19,3);mul(2,3,2);add(1,2,1);
load(21,2);mul(1,2,1);add(0,1,0);load(25,1);add(0,1,0);emit();
tile_regs_acquire();load(25,0);load(25,1);
load(3,2);load(0,3);mul(2,3,2);load(9,3);mul(2,3,2);add(0,2,0);
load(12,2);load(14,3);mul(2,3,2);add(1,2,1);
load(4,2);load(1,3);mul(2,3,2);load(10,3);mul(2,3,2);add(0,2,0);
load(15,2);load(17,3);mul(2,3,2);add(1,2,1);
load(5,2);load(2,3);mul(2,3,2);load(11,3);mul(2,3,2);add(0,2,0);
load(18,2);load(20,3);mul(2,3,2);add(1,2,1);
load(21,2);mul(1,2,1);add(0,1,0);load(25,1);add(0,1,0);emit();
tile_regs_acquire();load(25,0);load(25,1);
load(6,2);load(0,3);mul(2,3,2);load(9,3);mul(2,3,2);add(0,2,0);
load(13,2);load(14,3);mul(2,3,2);add(1,2,1);
load(7,2);load(1,3);mul(2,3,2);load(10,3);mul(2,3,2);add(0,2,0);
load(16,2);load(17,3);mul(2,3,2);add(1,2,1);
load(8,2);load(2,3);mul(2,3,2);load(11,3);mul(2,3,2);add(0,2,0);
load(19,2);load(20,3);mul(2,3,2);add(1,2,1);
load(21,2);mul(1,2,1);add(0,1,0);load(25,1);add(0,1,0);emit();
tile_regs_acquire();load(22,0);load(21,1);mul(0,1,0);emit();
tile_regs_acquire();load(23,0);load(21,1);mul(0,1,0);emit();
tile_regs_acquire();load(24,0);load(21,1);mul(0,1,0);emit();
tile_regs_acquire();load(21,0);emit();cb_pop_front(0,26);}
