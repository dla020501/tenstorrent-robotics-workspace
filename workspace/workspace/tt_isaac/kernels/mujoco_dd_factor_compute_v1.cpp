#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sqrt.h"
namespace ckernel::sfpu {
template<unsigned operation> inline void dd_step(){
 if constexpr(operation==3||operation==6){sfpi::vConstFloatPrgm0=2.f;}
 if constexpr(operation==4){sfpi::vConstIntPrgm0=0x5f1110a0;sfpi::vConstFloatPrgm1=2.2825186f;sfpi::vConstFloatPrgm2=2.2533049f;}
 for(unsigned i=0;i<8;i++){
  if constexpr(operation==3||operation==6){
   sfpi::vFloat a=sfpi::dst_reg[i],al=sfpi::dst_reg[32+i],b=sfpi::dst_reg[64+i];
   if constexpr(operation==6){b=b*2.f;}
   sfpi::vFloat inverse=sfpu_reciprocal_iter<2>(b),q=(a+al)*inverse;
   if constexpr(operation==6){v_if(b==0.f){q=0.f;}v_endif;}
   sfpi::dst_reg[i]=q;sfpi::dst_reg[32+i]=0.f;
  }
  if constexpr(operation==4){
   sfpi::vFloat a=sfpi::dst_reg[i];sfpi::dst_reg[i]=_calculate_sqrt_body_<false,false,false>(a);sfpi::dst_reg[32+i]=0.f;
  }
  if constexpr(operation==1||operation==5){
   sfpi::vFloat ah=sfpi::dst_reg[i],al=sfpi::dst_reg[32+i],bh=sfpi::dst_reg[64+i],bl=sfpi::dst_reg[96+i];
   if constexpr(operation==5){bh=-bh;bl=-bl;}
   sfpi::vFloat s=ah+bh,v=s-ah,e=(ah-(s-v))+(bh-v),low=e+(al+bl);
   sfpi::vFloat h=s+low,l=low-(h-s);sfpi::dst_reg[i]=h;sfpi::dst_reg[32+i]=l;
  }
  if constexpr(operation==2){
   {sfpi::vFloat a=sfpi::dst_reg[i],c=a*4097.f,h=c-(c-a);sfpi::dst_reg[128+i]=h;sfpi::dst_reg[160+i]=a-h;}
   {sfpi::vFloat b=sfpi::dst_reg[64+i],c=b*4097.f,h=c-(c-b);sfpi::dst_reg[192+i]=h;sfpi::dst_reg[224+i]=b-h;}
   sfpi::vFloat p=sfpi::vFloat(sfpi::dst_reg[i])*sfpi::vFloat(sfpi::dst_reg[64+i]);
   sfpi::vFloat e=sfpi::vFloat(sfpi::dst_reg[128+i])*sfpi::vFloat(sfpi::dst_reg[192+i])-p;
   e=e+sfpi::vFloat(sfpi::dst_reg[128+i])*sfpi::vFloat(sfpi::dst_reg[224+i]);
   e=e+sfpi::vFloat(sfpi::dst_reg[160+i])*sfpi::vFloat(sfpi::dst_reg[192+i]);
   e=e+sfpi::vFloat(sfpi::dst_reg[160+i])*sfpi::vFloat(sfpi::dst_reg[224+i]);
   e=e+sfpi::vFloat(sfpi::dst_reg[i])*sfpi::vFloat(sfpi::dst_reg[96+i]);
   e=e+sfpi::vFloat(sfpi::dst_reg[32+i])*sfpi::vFloat(sfpi::dst_reg[64+i]);
   e=e+sfpi::vFloat(sfpi::dst_reg[32+i])*sfpi::vFloat(sfpi::dst_reg[96+i]);
   sfpi::vFloat h=p+e,l=e-(h-p);sfpi::dst_reg[i]=h;sfpi::dst_reg[32+i]=l;
  }
 }
}
}
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template<unsigned operation> inline void contact_step(){
 for(unsigned i=0;i<8;i++){
  if constexpr(operation==8){
   sfpi::vFloat a=sfpi::dst_reg[i],b=sfpi::dst_reg[64+i],result=0.f;
   v_if(a<b){result=1.f;}v_elseif(a==b){sfpi::vFloat al=sfpi::dst_reg[32+i],bl=sfpi::dst_reg[96+i];v_if(al<bl){result=1.f;}v_endif;}v_endif;
   sfpi::dst_reg[i]=result;sfpi::dst_reg[32+i]=0.f;
  }
  if constexpr(operation==9){
   sfpi::vFloat c=sfpi::dst_reg[128+i],h=sfpi::dst_reg[64+i],l=sfpi::dst_reg[96+i];
   v_if(c!=0.f){h=sfpi::dst_reg[i];l=sfpi::dst_reg[32+i];}v_endif;
   sfpi::dst_reg[i]=h;sfpi::dst_reg[32+i]=l;
  }
  if constexpr(operation==10){sfpi::dst_reg[i]=0.000000000000000000e+00f;sfpi::dst_reg[32+i]=0.000000000000000000e+00f;}
  if constexpr(operation==11){sfpi::dst_reg[i]=1.000000000000000000e+00f;sfpi::dst_reg[32+i]=0.000000000000000000e+00f;}
  if constexpr(operation==12){sfpi::dst_reg[i]=1.000000003627493726e-15f;sfpi::dst_reg[32+i]=-3.627493647833321970e-24f;}
 }
}
}
#endif
inline void load_pair(unsigned cb,unsigned dst){cb_wait_front(cb,2);copy_init(cb);copy_tile(cb,0,dst);copy_tile(cb,1,dst+1);}
inline void save_pair(unsigned cb){tile_regs_commit();tile_regs_wait();cb_reserve_back(cb,2);pack_tile(0,cb);pack_tile(1,cb);cb_push_back(cb,2);tile_regs_release();}
void kernel_main(){compute_kernel_hw_startup(0,0);copy_init(0);add_binary_tile_init();
 // node 7: const
 tile_regs_acquire();
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<10>,0,VectorMode::RC));
 save_pair(1);
 // node 8: const
 tile_regs_acquire();
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<11>,0,VectorMode::RC));
 save_pair(2);
 // node 9: const
 tile_regs_acquire();
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<12>,0,VectorMode::RC));
 save_pair(3);
 // node 10: lt
 tile_regs_acquire();
 cb_wait_front(0,14);copy_init(0);copy_tile(0,6,0);copy_tile(0,7,1);
 load_pair(3,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(4);
 // node 11: select
 tile_regs_acquire();
 load_pair(3,0);
 cb_wait_front(0,14);copy_init(0);copy_tile(0,6,2);copy_tile(0,7,3);
 load_pair(4,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(5);
 cb_pop_front(4,2);
 cb_pop_front(3,2);
 // node 12: sqrtseed
 tile_regs_acquire();
 load_pair(5,0);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<4>,0,VectorMode::RC));
 save_pair(3);
 // node 13: mul
 tile_regs_acquire();
 load_pair(3,0);
 load_pair(3,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(4);
 // node 14: sub
 tile_regs_acquire();
 load_pair(5,0);
 load_pair(4,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(6);
 cb_pop_front(5,2);
 cb_pop_front(4,2);
 // node 15: add
 tile_regs_acquire();
 load_pair(3,0);
 load_pair(3,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(4);
 // node 16: lt
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(4,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(5);
 cb_pop_front(1,2);
 // node 17: select
 tile_regs_acquire();
 load_pair(4,0);
 load_pair(2,2);
 load_pair(5,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(1);
 cb_pop_front(5,2);
 cb_pop_front(4,2);
 // node 18: divseed
 tile_regs_acquire();
 load_pair(6,0);
 load_pair(1,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<3>,0,VectorMode::RC));
 save_pair(4);
 cb_pop_front(6,2);
 cb_pop_front(1,2);
 // node 19: add
 tile_regs_acquire();
 load_pair(3,0);
 load_pair(4,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(1);
 cb_pop_front(3,2);
 cb_pop_front(4,2);
 // node 20: divseed
 tile_regs_acquire();
 load_pair(2,0);
 load_pair(1,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<3>,0,VectorMode::RC));
 save_pair(3);
 // node 21: mul
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(3,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(4);
 // node 22: sub
 tile_regs_acquire();
 load_pair(2,0);
 load_pair(4,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(5);
 cb_pop_front(2,2);
 cb_pop_front(4,2);
 // node 23: divseed
 tile_regs_acquire();
 load_pair(5,0);
 load_pair(1,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<3>,0,VectorMode::RC));
 save_pair(2);
 cb_pop_front(5,2);
 // node 24: add
 tile_regs_acquire();
 load_pair(3,0);
 load_pair(2,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(4);
 cb_pop_front(3,2);
 cb_pop_front(2,2);
 // node 25: mul
 tile_regs_acquire();
 cb_wait_front(0,14);copy_init(0);copy_tile(0,2,0);copy_tile(0,3,1);
 load_pair(4,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(2);
 // node 26: mul
 tile_regs_acquire();
 cb_wait_front(0,14);copy_init(0);copy_tile(0,4,0);copy_tile(0,5,1);
 load_pair(4,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(3);
 cb_pop_front(4,2);
 // node 27: mul
 tile_regs_acquire();
 load_pair(2,0);
 load_pair(3,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(4);
 cb_pop_front(3,2);
 // node 28: sub
 tile_regs_acquire();
 cb_wait_front(0,14);copy_init(0);copy_tile(0,0,0);copy_tile(0,1,1);
 load_pair(4,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(3);
 cb_pop_front(4,2);
 // node 29: select
 tile_regs_acquire();
 load_pair(3,0);
 cb_wait_front(0,14);copy_init(0);copy_tile(0,0,2);copy_tile(0,1,3);
 cb_wait_front(0,14);copy_init(0);copy_tile(0,8,4);copy_tile(0,9,5);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(4);
 cb_pop_front(3,2);
 // node 30: select
 tile_regs_acquire();
 load_pair(2,0);
 load_pair(4,2);
 cb_wait_front(0,14);copy_init(0);copy_tile(0,10,4);copy_tile(0,11,5);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(3);
 cb_pop_front(2,2);
 cb_pop_front(4,2);
 // node 31: select
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(3,2);
 cb_wait_front(0,14);copy_init(0);copy_tile(0,12,4);copy_tile(0,13,5);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(2);
 cb_pop_front(1,2);
 cb_pop_front(3,2);
 cb_pop_front(0,14);cb_reserve_back(31,1);cb_push_back(31,1);
}
