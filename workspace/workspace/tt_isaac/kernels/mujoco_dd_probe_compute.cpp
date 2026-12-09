#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {
inline void dd_probe(){
 constexpr unsigned operation=get_compile_time_arg_val(0);
 for(unsigned i=0;i<8;i++){
  sfpi::vFloat ah=sfpi::dst_reg[i],al=sfpi::dst_reg[32+i],bh=sfpi::dst_reg[64+i],bl=sfpi::dst_reg[96+i];
  sfpi::vFloat h=ah,l=al;
  if constexpr(operation==1){
   sfpi::vFloat s=ah+bh,v=s-ah,e=(ah-(s-v))+(bh-v),low=e+(al+bl);
   h=s+low;l=low-(h-s);
  }
  if constexpr(operation==2){
   sfpi::vFloat p=ah*bh,ac=ah*4097.f,as=ac-(ac-ah),ar=ah-as,bc=bh*4097.f,bs=bc-(bc-bh),br=bh-bs;
   sfpi::vFloat e=((as*bs-p)+as*br+ar*bs)+ar*br;
   sfpi::vFloat low=((e+ah*bl)+al*bh)+al*bl;
   h=p+low;l=low-(h-p);
  }
  sfpi::dst_reg[i]=h;sfpi::dst_reg[32+i]=l;
 }
}
}
#endif
void kernel_main(){
 compute_kernel_hw_startup(0,16);copy_init(0);add_binary_tile_init();
 cb_wait_front(0,1);cb_wait_front(1,1);cb_wait_front(2,1);cb_wait_front(3,1);tile_regs_acquire();
 copy_tile(0,0,0);copy_tile(1,0,1);copy_tile(2,0,2);copy_tile(3,0,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_probe,0,VectorMode::RC));
 tile_regs_commit();tile_regs_wait();cb_reserve_back(16,1);cb_reserve_back(17,1);pack_tile(0,16);pack_tile(1,17);cb_push_back(16,1);cb_push_back(17,1);
 cb_pop_front(0,1);cb_pop_front(1,1);cb_pop_front(2,1);cb_pop_front(3,1);tile_regs_release();
}
