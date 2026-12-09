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
inline void dd_accumulate(unsigned a,unsigned b){
 sfpi::vFloat ah=sfpi::dst_reg[a],al=sfpi::dst_reg[32+a],bh=sfpi::dst_reg[b],bl=sfpi::dst_reg[32+b];
 sfpi::vFloat s=ah+bh,v=s-ah,e=(ah-(s-v))+(bh-v),low=e+(al+bl),h=s+low,l=low-(h-s);
 sfpi::dst_reg[a]=h;sfpi::dst_reg[32+a]=l;
}
inline void dd_horizontal(unsigned a){
 for(unsigned shift=4;shift;shift/=2){
  sfpi::vFloat ah=sfpi::dst_reg[a],al=sfpi::dst_reg[32+a],bh=ah,bl=al;
  for(unsigned i=0;i<shift;i++){bh=sfpi::subvec_shflror1(bh);bl=sfpi::subvec_shflror1(bl);}
  sfpi::vFloat s=ah+bh,v=s-ah,e=(ah-(s-v))+(bh-v),low=e+(al+bl),h=s+low,l=low-(h-s);
  sfpi::dst_reg[a]=h;sfpi::dst_reg[32+a]=l;
 }
}
inline void dd_row_sum(){
 for(unsigned face=0;face<2;face++)for(unsigned group=0;group<4;group++){
  unsigned a=face*16+group*2;
  dd_accumulate(a,a+8);dd_accumulate(a+1,a+9);
  dd_horizontal(a);dd_horizontal(a+1);dd_accumulate(a,a+1);
 }
}
}
#endif
void kernel_main(){
 compute_kernel_hw_startup(0,16);copy_init(0);add_binary_tile_init();
 for(unsigned cb=0;cb<4;cb++)cb_wait_front(cb,2);
 for(unsigned tile=0;tile<2;tile++){
  tile_regs_acquire();
  for(unsigned cb=0;cb<4;cb++){copy_init(cb);copy_tile(cb,tile,cb);}
  MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<2>,0,VectorMode::RC));
  tile_regs_commit();tile_regs_wait();cb_reserve_back(18,1);cb_reserve_back(19,1);pack_tile(0,18);pack_tile(1,19);cb_push_back(18,1);cb_push_back(19,1);tile_regs_release();
 }
 cb_wait_front(18,2);cb_wait_front(19,2);tile_regs_acquire();
 copy_init(18);copy_tile(18,0,0);copy_tile(18,1,2);copy_init(19);copy_tile(19,0,1);copy_tile(19,1,3);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_step<1>,0,VectorMode::RC));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_row_sum,0,VectorMode::RC_custom));
 tile_regs_commit();tile_regs_wait();cb_reserve_back(16,1);cb_reserve_back(17,1);pack_tile(0,16);pack_tile(1,17);cb_push_back(16,1);cb_push_back(17,1);tile_regs_release();
 for(unsigned cb=0;cb<4;cb++){cb_pop_front(cb,2);}cb_pop_front(18,2);cb_pop_front(19,2);
}
