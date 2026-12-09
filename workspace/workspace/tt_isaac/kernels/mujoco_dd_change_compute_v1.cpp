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
  if constexpr(operation==12){sfpi::dst_reg[i]=5.000000000000000000e-01f;sfpi::dst_reg[32+i]=0.000000000000000000e+00f;}
  if constexpr(operation==13){sfpi::dst_reg[i]=1.000000003627493726e-15f;sfpi::dst_reg[32+i]=-3.627493647833321970e-24f;}
 }
}
}
#endif
inline void load_pair(unsigned cb,unsigned dst){cb_wait_front(cb,2);copy_init(cb);copy_tile(cb,0,dst);copy_tile(cb,1,dst+1);}
inline void save_pair(unsigned cb){tile_regs_commit();tile_regs_wait();cb_reserve_back(cb,2);pack_tile(0,cb);pack_tile(1,cb);cb_push_back(cb,2);tile_regs_release();}
void kernel_main(){compute_kernel_hw_startup(0,0);copy_init(0);add_binary_tile_init();
 // node 12: const
 tile_regs_acquire();
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<10>,0,VectorMode::RC));
 save_pair(1);
 // node 13: const
 tile_regs_acquire();
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<11>,0,VectorMode::RC));
 save_pair(2);
 // node 14: const
 tile_regs_acquire();
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<12>,0,VectorMode::RC));
 save_pair(3);
 // node 15: const
 tile_regs_acquire();
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<13>,0,VectorMode::RC));
 save_pair(4);
 // node 16: mul
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,0,0);copy_tile(0,1,1);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,22,2);copy_tile(0,23,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(5);
 // node 17: mul
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,2,0);copy_tile(0,3,1);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,18,2);copy_tile(0,19,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(6);
 // node 18: mul
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,4,0);copy_tile(0,5,1);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,20,2);copy_tile(0,21,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(7);
 // node 19: mul
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,6,0);copy_tile(0,7,1);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,22,2);copy_tile(0,23,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(8);
 // node 20: mul
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,8,0);copy_tile(0,9,1);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,18,2);copy_tile(0,19,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(9);
 // node 21: mul
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,10,0);copy_tile(0,11,1);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,20,2);copy_tile(0,21,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(10);
 // node 22: add
 tile_regs_acquire();
 load_pair(5,0);
 load_pair(8,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(11);
 // node 23: add
 tile_regs_acquire();
 load_pair(6,0);
 load_pair(9,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(12);
 // node 24: add
 tile_regs_acquire();
 load_pair(7,0);
 load_pair(10,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(13);
 // node 25: mul
 tile_regs_acquire();
 load_pair(6,0);
 load_pair(6,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(14);
 // node 26: mul
 tile_regs_acquire();
 load_pair(7,0);
 load_pair(7,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(15);
 // node 27: add
 tile_regs_acquire();
 load_pair(14,0);
 load_pair(15,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(16);
 cb_pop_front(14,2);
 cb_pop_front(15,2);
 // node 28: sqrtseed
 tile_regs_acquire();
 load_pair(16,0);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<4>,0,VectorMode::RC));
 save_pair(14);
 // node 29: mul
 tile_regs_acquire();
 load_pair(14,0);
 load_pair(14,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(15);
 // node 30: sub
 tile_regs_acquire();
 load_pair(16,0);
 load_pair(15,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(17);
 cb_pop_front(16,2);
 cb_pop_front(15,2);
 // node 31: add
 tile_regs_acquire();
 load_pair(14,0);
 load_pair(14,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(15);
 // node 32: lt
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(15,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(16);
 // node 33: select
 tile_regs_acquire();
 load_pair(15,0);
 load_pair(2,2);
 load_pair(16,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(18);
 cb_pop_front(16,2);
 cb_pop_front(15,2);
 // node 34: divseed
 tile_regs_acquire();
 load_pair(17,0);
 load_pair(18,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<3>,0,VectorMode::RC));
 save_pair(15);
 cb_pop_front(17,2);
 cb_pop_front(18,2);
 // node 35: add
 tile_regs_acquire();
 load_pair(14,0);
 load_pair(15,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(16);
 cb_pop_front(14,2);
 cb_pop_front(15,2);
 // node 36: lt
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(16,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(14);
 // node 37: mul
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,22,0);copy_tile(0,23,1);
 load_pair(16,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(15);
 // node 38: mul
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,22,0);copy_tile(0,23,1);
 load_pair(5,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(17);
 // node 39: add
 tile_regs_acquire();
 load_pair(17,0);
 load_pair(16,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(18);
 cb_pop_front(17,2);
 // node 40: lt
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(18,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(17);
 cb_pop_front(18,2);
 // node 41: sub
 tile_regs_acquire();
 load_pair(2,0);
 load_pair(17,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(18);
 // node 42: lt
 tile_regs_acquire();
 load_pair(5,0);
 load_pair(1,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(19);
 // node 43: select
 tile_regs_acquire();
 load_pair(18,0);
 load_pair(19,2);
 load_pair(14,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(20);
 cb_pop_front(18,2);
 cb_pop_front(19,2);
 // node 44: lt
 tile_regs_acquire();
 load_pair(5,0);
 load_pair(15,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(18);
 // node 45: mul
 tile_regs_acquire();
 load_pair(14,0);
 load_pair(18,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(19);
 cb_pop_front(14,2);
 cb_pop_front(18,2);
 // node 46: mul
 tile_regs_acquire();
 load_pair(19,0);
 load_pair(17,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(14);
 cb_pop_front(19,2);
 cb_pop_front(17,2);
 // node 47: sub
 tile_regs_acquire();
 load_pair(5,0);
 load_pair(15,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(17);
 cb_pop_front(5,2);
 cb_pop_front(15,2);
 // node 48: mul
 tile_regs_acquire();
 load_pair(12,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(5);
 cb_pop_front(12,2);
 // node 49: mul
 tile_regs_acquire();
 load_pair(13,0);
 load_pair(13,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(12);
 cb_pop_front(13,2);
 // node 50: add
 tile_regs_acquire();
 load_pair(5,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(13);
 cb_pop_front(5,2);
 cb_pop_front(12,2);
 // node 51: sqrtseed
 tile_regs_acquire();
 load_pair(13,0);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<4>,0,VectorMode::RC));
 save_pair(5);
 // node 52: mul
 tile_regs_acquire();
 load_pair(5,0);
 load_pair(5,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(12);
 // node 53: sub
 tile_regs_acquire();
 load_pair(13,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(15);
 cb_pop_front(13,2);
 cb_pop_front(12,2);
 // node 54: add
 tile_regs_acquire();
 load_pair(5,0);
 load_pair(5,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(12);
 // node 55: lt
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(13);
 // node 56: select
 tile_regs_acquire();
 load_pair(12,0);
 load_pair(2,2);
 load_pair(13,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(18);
 cb_pop_front(13,2);
 cb_pop_front(12,2);
 // node 57: divseed
 tile_regs_acquire();
 load_pair(15,0);
 load_pair(18,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<3>,0,VectorMode::RC));
 save_pair(12);
 cb_pop_front(15,2);
 cb_pop_front(18,2);
 // node 58: add
 tile_regs_acquire();
 load_pair(5,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(13);
 cb_pop_front(5,2);
 cb_pop_front(12,2);
 // node 59: lt
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(13,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(5);
 // node 60: mul
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,22,0);copy_tile(0,23,1);
 load_pair(13,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(12);
 // node 61: mul
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,22,0);copy_tile(0,23,1);
 load_pair(11,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(15);
 // node 62: add
 tile_regs_acquire();
 load_pair(15,0);
 load_pair(13,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(18);
 cb_pop_front(15,2);
 // node 63: lt
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(18,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(15);
 cb_pop_front(18,2);
 // node 64: sub
 tile_regs_acquire();
 load_pair(2,0);
 load_pair(15,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(18);
 // node 65: lt
 tile_regs_acquire();
 load_pair(11,0);
 load_pair(1,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(19);
 // node 66: select
 tile_regs_acquire();
 load_pair(18,0);
 load_pair(19,2);
 load_pair(5,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(21);
 cb_pop_front(18,2);
 cb_pop_front(19,2);
 // node 67: lt
 tile_regs_acquire();
 load_pair(11,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(18);
 // node 68: mul
 tile_regs_acquire();
 load_pair(5,0);
 load_pair(18,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(19);
 cb_pop_front(5,2);
 cb_pop_front(18,2);
 // node 69: mul
 tile_regs_acquire();
 load_pair(19,0);
 load_pair(15,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(5);
 cb_pop_front(19,2);
 cb_pop_front(15,2);
 // node 70: sub
 tile_regs_acquire();
 load_pair(11,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(15);
 cb_pop_front(11,2);
 cb_pop_front(12,2);
 // node 71: mul
 tile_regs_acquire();
 load_pair(20,0);
 load_pair(21,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(11);
 // node 72: select
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,0,0);copy_tile(0,1,1);
 load_pair(1,2);
 load_pair(20,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(12);
 // node 73: add
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,0,0);copy_tile(0,1,1);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,6,2);copy_tile(0,7,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(18);
 // node 74: select
 tile_regs_acquire();
 load_pair(18,0);
 load_pair(1,2);
 load_pair(21,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(19);
 cb_pop_front(18,2);
 // node 75: sub
 tile_regs_acquire();
 load_pair(19,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(18);
 cb_pop_front(19,2);
 // node 76: select
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,6,0);copy_tile(0,7,1);
 load_pair(18,2);
 load_pair(11,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(19);
 cb_pop_front(18,2);
 // node 77: mul
 tile_regs_acquire();
 load_pair(3,0);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,12,2);copy_tile(0,13,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(18);
 // node 78: add
 tile_regs_acquire();
 load_pair(12,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(22);
 cb_pop_front(12,2);
 // node 79: add
 tile_regs_acquire();
 load_pair(22,0);
 load_pair(19,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(12);
 cb_pop_front(22,2);
 // node 80: mul
 tile_regs_acquire();
 load_pair(19,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(22);
 cb_pop_front(19,2);
 cb_pop_front(12,2);
 // node 81: mul
 tile_regs_acquire();
 load_pair(18,0);
 load_pair(22,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(12);
 cb_pop_front(18,2);
 cb_pop_front(22,2);
 // node 82: add
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(18);
 cb_pop_front(12,2);
 // node 83: select
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,2,0);copy_tile(0,3,1);
 load_pair(1,2);
 load_pair(20,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(12);
 // node 84: add
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,2,0);copy_tile(0,3,1);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,8,2);copy_tile(0,9,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(19);
 // node 85: select
 tile_regs_acquire();
 load_pair(19,0);
 load_pair(1,2);
 load_pair(21,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(22);
 cb_pop_front(19,2);
 // node 86: sub
 tile_regs_acquire();
 load_pair(22,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(19);
 cb_pop_front(22,2);
 // node 87: select
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,8,0);copy_tile(0,9,1);
 load_pair(19,2);
 load_pair(11,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(22);
 cb_pop_front(19,2);
 // node 88: mul
 tile_regs_acquire();
 load_pair(3,0);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,14,2);copy_tile(0,15,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(19);
 // node 89: add
 tile_regs_acquire();
 load_pair(12,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(23);
 cb_pop_front(12,2);
 // node 90: add
 tile_regs_acquire();
 load_pair(23,0);
 load_pair(22,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(12);
 cb_pop_front(23,2);
 // node 91: mul
 tile_regs_acquire();
 load_pair(22,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(23);
 cb_pop_front(22,2);
 cb_pop_front(12,2);
 // node 92: mul
 tile_regs_acquire();
 load_pair(19,0);
 load_pair(23,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(12);
 cb_pop_front(19,2);
 cb_pop_front(23,2);
 // node 93: add
 tile_regs_acquire();
 load_pair(18,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(19);
 cb_pop_front(18,2);
 cb_pop_front(12,2);
 // node 94: select
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,4,0);copy_tile(0,5,1);
 load_pair(1,2);
 load_pair(20,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(12);
 cb_pop_front(20,2);
 // node 95: add
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,4,0);copy_tile(0,5,1);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,10,2);copy_tile(0,11,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(18);
 // node 96: select
 tile_regs_acquire();
 load_pair(18,0);
 load_pair(1,2);
 load_pair(21,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(20);
 cb_pop_front(21,2);
 cb_pop_front(18,2);
 // node 97: sub
 tile_regs_acquire();
 load_pair(20,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(18);
 cb_pop_front(20,2);
 // node 98: select
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,10,0);copy_tile(0,11,1);
 load_pair(18,2);
 load_pair(11,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(20);
 cb_pop_front(11,2);
 cb_pop_front(18,2);
 // node 99: mul
 tile_regs_acquire();
 load_pair(3,0);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,16,2);copy_tile(0,17,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(11);
 // node 100: add
 tile_regs_acquire();
 load_pair(12,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(18);
 cb_pop_front(12,2);
 // node 101: add
 tile_regs_acquire();
 load_pair(18,0);
 load_pair(20,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(12);
 cb_pop_front(18,2);
 // node 102: mul
 tile_regs_acquire();
 load_pair(20,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(18);
 cb_pop_front(20,2);
 cb_pop_front(12,2);
 // node 103: mul
 tile_regs_acquire();
 load_pair(11,0);
 load_pair(18,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(12);
 cb_pop_front(11,2);
 cb_pop_front(18,2);
 // node 104: add
 tile_regs_acquire();
 load_pair(19,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(11);
 cb_pop_front(19,2);
 cb_pop_front(12,2);
 // node 105: add
 tile_regs_acquire();
 load_pair(16,0);
 load_pair(13,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(12);
 cb_pop_front(16,2);
 cb_pop_front(13,2);
 // node 106: lt
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(12,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(13);
 // node 107: select
 tile_regs_acquire();
 load_pair(12,0);
 load_pair(2,2);
 load_pair(13,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(16);
 cb_pop_front(13,2);
 cb_pop_front(12,2);
 // node 108: add
 tile_regs_acquire();
 load_pair(6,0);
 load_pair(6,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(12);
 cb_pop_front(6,2);
 // node 109: add
 tile_regs_acquire();
 load_pair(12,0);
 load_pair(9,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(6);
 cb_pop_front(12,2);
 // node 110: mul
 tile_regs_acquire();
 load_pair(9,0);
 load_pair(6,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(12);
 cb_pop_front(9,2);
 cb_pop_front(6,2);
 // node 111: add
 tile_regs_acquire();
 load_pair(7,0);
 load_pair(7,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(6);
 cb_pop_front(7,2);
 // node 112: add
 tile_regs_acquire();
 load_pair(6,0);
 load_pair(10,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(7);
 cb_pop_front(6,2);
 // node 113: mul
 tile_regs_acquire();
 load_pair(10,0);
 load_pair(7,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(6);
 cb_pop_front(10,2);
 cb_pop_front(7,2);
 // node 114: add
 tile_regs_acquire();
 load_pair(12,0);
 load_pair(6,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(7);
 cb_pop_front(12,2);
 cb_pop_front(6,2);
 // node 115: divseed
 tile_regs_acquire();
 load_pair(7,0);
 load_pair(16,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<3>,0,VectorMode::RC));
 save_pair(6);
 // node 116: mul
 tile_regs_acquire();
 load_pair(16,0);
 load_pair(6,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(9);
 // node 117: sub
 tile_regs_acquire();
 load_pair(7,0);
 load_pair(9,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(10);
 cb_pop_front(7,2);
 cb_pop_front(9,2);
 // node 118: divseed
 tile_regs_acquire();
 load_pair(10,0);
 load_pair(16,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<3>,0,VectorMode::RC));
 save_pair(7);
 cb_pop_front(10,2);
 cb_pop_front(16,2);
 // node 119: add
 tile_regs_acquire();
 load_pair(6,0);
 load_pair(7,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(9);
 cb_pop_front(6,2);
 cb_pop_front(7,2);
 // node 120: select
 tile_regs_acquire();
 load_pair(17,0);
 load_pair(1,2);
 load_pair(14,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(6);
 cb_pop_front(17,2);
 // node 121: select
 tile_regs_acquire();
 load_pair(15,0);
 load_pair(1,2);
 load_pair(5,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(7);
 cb_pop_front(15,2);
 cb_pop_front(1,2);
 // node 122: mul
 tile_regs_acquire();
 load_pair(14,0);
 load_pair(5,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(1);
 cb_pop_front(14,2);
 cb_pop_front(5,2);
 // node 123: mul
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,22,0);copy_tile(0,23,1);
 load_pair(9,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(5);
 cb_pop_front(9,2);
 // node 124: sub
 tile_regs_acquire();
 load_pair(8,0);
 load_pair(5,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(9);
 cb_pop_front(8,2);
 cb_pop_front(5,2);
 // node 125: sub
 tile_regs_acquire();
 load_pair(7,0);
 load_pair(6,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(5);
 cb_pop_front(7,2);
 // node 126: select
 tile_regs_acquire();
 load_pair(9,0);
 load_pair(5,2);
 load_pair(1,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(7);
 cb_pop_front(1,2);
 cb_pop_front(9,2);
 cb_pop_front(5,2);
 // node 127: mul
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,22,0);copy_tile(0,23,1);
 cb_wait_front(0,24);copy_init(0);copy_tile(0,22,2);copy_tile(0,23,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(1);
 // node 128: add
 tile_regs_acquire();
 load_pair(2,0);
 load_pair(1,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(5);
 cb_pop_front(2,2);
 // node 129: mul
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(5,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(2);
 cb_pop_front(1,2);
 cb_pop_front(5,2);
 // node 130: lt
 tile_regs_acquire();
 load_pair(2,0);
 load_pair(4,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<8>,0,VectorMode::RC));
 save_pair(1);
 // node 131: select
 tile_regs_acquire();
 load_pair(4,0);
 load_pair(2,2);
 load_pair(1,4);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC));
 save_pair(5);
 cb_pop_front(1,2);
 cb_pop_front(4,2);
 cb_pop_front(2,2);
 // node 132: divseed
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,12,0);copy_tile(0,13,1);
 load_pair(5,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<3>,0,VectorMode::RC));
 save_pair(1);
 // node 133: mul
 tile_regs_acquire();
 load_pair(5,0);
 load_pair(1,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(2);
 // node 134: sub
 tile_regs_acquire();
 cb_wait_front(0,24);copy_init(0);copy_tile(0,12,0);copy_tile(0,13,1);
 load_pair(2,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
 save_pair(4);
 cb_pop_front(2,2);
 // node 135: divseed
 tile_regs_acquire();
 load_pair(4,0);
 load_pair(5,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<3>,0,VectorMode::RC));
 save_pair(2);
 cb_pop_front(4,2);
 cb_pop_front(5,2);
 // node 136: add
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(2,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(4);
 cb_pop_front(1,2);
 cb_pop_front(2,2);
 // node 137: mul
 tile_regs_acquire();
 load_pair(3,0);
 load_pair(4,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(1);
 cb_pop_front(3,2);
 cb_pop_front(4,2);
 // node 138: add
 tile_regs_acquire();
 load_pair(6,0);
 load_pair(6,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(2);
 cb_pop_front(6,2);
 // node 139: add
 tile_regs_acquire();
 load_pair(2,0);
 load_pair(7,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(3);
 cb_pop_front(2,2);
 // node 140: mul
 tile_regs_acquire();
 load_pair(7,0);
 load_pair(3,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(2);
 cb_pop_front(7,2);
 cb_pop_front(3,2);
 // node 141: mul
 tile_regs_acquire();
 load_pair(1,0);
 load_pair(2,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(3);
 cb_pop_front(1,2);
 cb_pop_front(2,2);
 // node 142: add
 tile_regs_acquire();
 load_pair(11,0);
 load_pair(3,2);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(1);
 cb_pop_front(11,2);
 cb_pop_front(3,2);
 cb_pop_front(0,24);cb_reserve_back(31,1);cb_push_back(31,1);
}
