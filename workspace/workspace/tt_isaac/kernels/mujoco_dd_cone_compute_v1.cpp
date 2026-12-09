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
inline void load_four(unsigned a,unsigned b,unsigned c,unsigned d){
 cb_wait_front(a,1);cb_wait_front(b,1);cb_wait_front(c,1);cb_wait_front(d,1);tile_regs_acquire();
 copy_tile_to_dst_init_short(a);copy_tile(a,0,0);copy_tile_to_dst_init_short(b);copy_tile(b,0,1);copy_tile_to_dst_init_short(c);copy_tile(c,0,2);copy_tile_to_dst_init_short(d);copy_tile(d,0,3);
}
inline void save_pair(unsigned a,unsigned b){
 tile_regs_commit();tile_regs_wait();cb_reserve_back(a,1);cb_reserve_back(b,1);pack_tile(0,a);pack_tile(1,b);cb_push_back(a,1);cb_push_back(b,1);tile_regs_release();
}
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline sfpi::vFloat negative(unsigned hi,unsigned lo,unsigned i){
 sfpi::vFloat h=sfpi::dst_reg[hi+i],l=sfpi::dst_reg[lo+i],result=0.f;
 v_if(h<0.f){result=1.f;}v_elseif(h==0.f){v_if(l<0.f){result=1.f;}v_endif;}v_endif;
 return result;
}
inline void classify(){
 for(unsigned i=0;i<8;i++){
  sfpi::vFloat tp=0.f;
  {sfpi::vFloat h=sfpi::dst_reg[64+i],l=sfpi::dst_reg[96+i];v_if(h>0.f){tp=1.f;}v_elseif(h==0.f){v_if(l>0.f){tp=1.f;}v_endif;}v_endif;}
  sfpi::vFloat total_positive=0.f;
  {sfpi::vFloat h=sfpi::dst_reg[128+i],l=sfpi::dst_reg[160+i];v_if(h>0.f){total_positive=1.f;}v_elseif(h==0.f){v_if(l>0.f){total_positive=1.f;}v_endif;}v_endif;}
  sfpi::vFloat bottom=0.f;
  v_if(tp==0.f){bottom=negative(0,32,i);}v_else{v_if(total_positive==0.f){bottom=1.f;}v_endif;}v_endif;
  sfpi::dst_reg[128+i]=bottom;
  sfpi::vFloat less=0.f;
  {sfpi::vFloat a=sfpi::dst_reg[i],b=sfpi::dst_reg[192+i];v_if(a<b){less=1.f;}v_elseif(a==b){sfpi::vFloat al=sfpi::dst_reg[32+i],bl=sfpi::dst_reg[224+i];v_if(al<bl){less=1.f;}v_endif;}v_endif;}
  sfpi::vFloat middle=tp*total_positive*less;
  sfpi::dst_reg[i]=sfpi::vFloat(sfpi::dst_reg[128+i]);sfpi::dst_reg[32+i]=middle;
 }
}
}
#endif
void kernel_main(){
 constexpr unsigned operation=7;
 compute_kernel_hw_startup(0,16);copy_init(0);add_binary_tile_init();
 if constexpr(operation==7){
  load_four(0,1,0,1);
  MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
  save_pair(28,29);load_four(2,3,2,3);
  MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
  save_pair(30,31);load_four(28,29,30,31);
  MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
  save_pair(26,27);load_four(26,27,2,3);
 }else{load_four(0,1,2,3);}
 constexpr unsigned seed_operation=operation==7?4:operation;
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<seed_operation>,0,VectorMode::RC));
 if constexpr(operation<=2){save_pair(8,9);}
 else{
  save_pair(18,19);
  if constexpr(operation==3){load_four(2,3,18,19);}else{load_four(18,19,18,19);}
  MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
  save_pair(20,21);
  if constexpr(operation==7){load_four(26,27,20,21);}else{load_four(0,1,20,21);}
  MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<5>,0,VectorMode::RC));
  save_pair(22,23);
  if constexpr(operation==3){
   load_four(22,23,2,3);
   MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<3>,0,VectorMode::RC));
  }else{
   load_four(22,23,18,19);
   MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<6>,0,VectorMode::RC));
  }
  save_pair(24,25);load_four(18,19,24,25);
  MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
  save_pair(8,9);
  for(unsigned cb=18;cb<=25;cb++)cb_pop_front(cb,1);
 }
 if constexpr(operation==7){for(unsigned cb=26;cb<=31;cb++)cb_pop_front(cb,1);}
 load_four(6,7,4,5);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(18,19);load_four(18,19,8,9);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 save_pair(20,21);load_four(6,7,8,9);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
 save_pair(22,23);load_four(4,5,8,9);
 cb_wait_front(20,1);cb_wait_front(21,1);cb_wait_front(22,1);cb_wait_front(23,1);
 copy_init(20);copy_tile(20,0,4);copy_init(21);copy_tile(21,0,5);copy_init(22);copy_tile(22,0,6);copy_init(23);copy_tile(23,0,7);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,classify,0,VectorMode::RC));
 save_pair(16,17);
 for(unsigned cb=0;cb<10;cb++)cb_pop_front(cb,1);
 for(unsigned cb=18;cb<24;cb++)cb_pop_front(cb,1);
}
