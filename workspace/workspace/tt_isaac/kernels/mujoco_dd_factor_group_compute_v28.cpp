#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sqrt.h"
namespace ckernel::sfpu {
template<unsigned operation> inline void dd_column_step(){
 if constexpr(operation==3||operation==6){sfpi::vConstFloatPrgm0=2.f;}
 if constexpr(operation==4){sfpi::vConstIntPrgm0=0x5f1110a0;sfpi::vConstFloatPrgm1=2.2825186f;sfpi::vConstFloatPrgm2=2.2533049f;}
 for(unsigned i=0;i<2;i++){
  if constexpr(operation==29){sfpi::vFloat flag=sfpi::dst_reg[200+i];sfpi::dst_reg[2+i]=flag;sfpi::dst_reg[34+i]=sfpi::vFloat(sfpi::dst_reg[202+i]);}
  if constexpr(operation==24){sfpi::vFloat h=sfpi::dst_reg[i],l=sfpi::dst_reg[32+i],corrected=0.f,near=0.f;
   v_if(h<1e-12f){near=1.f;}v_endif;
   v_if(h<1.000000003627493726e-15f){h=1.000000003627493726e-15f;l=-3.627493647833321970e-24f;corrected=1.f;}
   v_elseif(h==1.000000003627493726e-15f){v_if(l<-3.627493647833321970e-24f){h=1.000000003627493726e-15f;l=-3.627493647833321970e-24f;corrected=1.f;}v_endif;}v_endif;
   sfpi::dst_reg[i]=h;sfpi::dst_reg[32+i]=l;sfpi::dst_reg[134+i]=h;sfpi::dst_reg[166+i]=l;sfpi::dst_reg[200+i]=corrected;sfpi::dst_reg[202+i]=near;
  }
  if constexpr(operation==25){sfpi::vFloat h=sfpi::dst_reg[134+i],l=sfpi::dst_reg[166+i];sfpi::dst_reg[i]=h;sfpi::dst_reg[32+i]=l;}
  if constexpr(operation==26){sfpi::vFloat h=sfpi::dst_reg[i],l=sfpi::dst_reg[32+i];sfpi::dst_reg[134+i]=h;sfpi::dst_reg[166+i]=l;sfpi::dst_reg[64+i]=h;sfpi::dst_reg[96+i]=l;}
  if constexpr(operation==27){sfpi::dst_reg[i]=1.f;sfpi::dst_reg[32+i]=0.f;}
  if constexpr(operation==28){sfpi::vFloat h=sfpi::dst_reg[134+i],l=sfpi::dst_reg[166+i];sfpi::dst_reg[64+i]=h;sfpi::dst_reg[96+i]=l;}

  if constexpr(operation==20){sfpi::vFloat h=sfpi::dst_reg[i],l=sfpi::dst_reg[32+i];sfpi::dst_reg[130+i]=h;sfpi::dst_reg[162+i]=l;sfpi::dst_reg[64+i]=h;sfpi::dst_reg[96+i]=l;}
  if constexpr(operation==21){sfpi::vFloat h=sfpi::dst_reg[130+i],l=sfpi::dst_reg[162+i];sfpi::dst_reg[64+i]=h;sfpi::dst_reg[96+i]=l;}
  if constexpr(operation==22){sfpi::vFloat h=sfpi::dst_reg[130+i],l=sfpi::dst_reg[162+i];sfpi::dst_reg[i]=h;sfpi::dst_reg[32+i]=l;}
  if constexpr(operation==23){sfpi::vFloat h=sfpi::dst_reg[i],l=sfpi::dst_reg[32+i];sfpi::dst_reg[64+i]=h;sfpi::dst_reg[96+i]=l;}

  if constexpr(operation==3||operation==6){
   sfpi::vFloat a=sfpi::dst_reg[i],al=sfpi::dst_reg[32+i],b=sfpi::dst_reg[64+i];
   if constexpr(operation==6){b=b*2.f;}
   sfpi::vFloat inverse=sfpu_reciprocal_iter<2>(b),q=(a+al)*inverse;
   if constexpr(operation==6){v_if(b==0.f){q=0.f;}v_endif;}
   sfpi::dst_reg[i]=q;sfpi::dst_reg[32+i]=0.f;sfpi::dst_reg[64+i]=q;sfpi::dst_reg[96+i]=0.f;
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
   sfpi::vFloat h=p+e,l=e-(h-p);sfpi::dst_reg[i]=h;sfpi::dst_reg[32+i]=l;sfpi::dst_reg[64+i]=h;sfpi::dst_reg[96+i]=l;
  }
 }
}
}
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template<unsigned operation> inline void contact_step(){
 for(unsigned i=0;i<2;i++){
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

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template<unsigned operation> inline void dd_rank_step(unsigned pivot,unsigned lane){
 if constexpr(operation==3||operation==6){sfpi::vConstFloatPrgm0=2.f;}
 if constexpr(operation==4){sfpi::vConstIntPrgm0=0x5f1110a0;sfpi::vConstFloatPrgm1=2.2825186f;sfpi::vConstFloatPrgm2=2.2533049f;}
 for(unsigned face=0;face<4;face++)for(unsigned group=0;group<8;group++){
  unsigned i=face*8+group,row=lane/2*32+face/2*16+(group/2)*4,col=lane%2*32+face%2*16+group%2;
  if(row>=54||col>=54||row+3<=pivot||col+14<=pivot||row+3<col)continue;
  if constexpr(operation==3||operation==6){
   sfpi::vFloat a=sfpi::dst_reg[i],al=sfpi::dst_reg[32+i],b=sfpi::dst_reg[64+i];
   if constexpr(operation==6){b=b*2.f;}
   sfpi::vFloat inverse=sfpu_reciprocal_iter<2>(b),q=(a+al)*inverse;
   if constexpr(operation==6){v_if(b==0.f){q=0.f;}v_endif;}
   sfpi::dst_reg[i]=q;sfpi::dst_reg[32+i]=0.f;sfpi::dst_reg[64+i]=q;sfpi::dst_reg[96+i]=0.f;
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
   sfpi::vFloat h=p+e,l=e-(h-p);sfpi::dst_reg[i]=h;sfpi::dst_reg[32+i]=l;sfpi::dst_reg[64+i]=h;sfpi::dst_reg[96+i]=l;
  }
 }
}
}
#endif
inline void load_pair(unsigned cb,unsigned dst){cb_wait_front(cb,2);copy_init(cb);copy_tile(cb,0,dst);copy_tile(cb,1,dst+1);}
inline void save_pair(unsigned cb){tile_regs_commit();tile_regs_wait();cb_reserve_back(cb,2);pack_tile(0,cb);pack_tile(1,cb);cb_push_back(cb,2);tile_regs_release();}
void kernel_main(){compute_kernel_hw_startup(0,0);copy_init(0);add_binary_tile_init();
 constexpr unsigned lane=get_compile_time_arg_val(0);
 for(unsigned pivot=0;pivot<54;pivot++){
 if constexpr(lane==0){
 tile_regs_acquire();cb_wait_front(0,6);copy_init(0);copy_tile(0,2,0);copy_tile(0,3,1);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<24>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<4>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<20>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<2>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<25>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<5>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<21>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<6>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<22>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<1>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<26>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<27>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<3>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<20>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<25>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<2>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<27>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<5>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<28>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<3>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<22>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<1>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<23>,0,VectorMode::RC_custom));
 copy_init(0);copy_tile(0,0,0);copy_tile(0,1,1);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<2>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<25>,0,VectorMode::RC_custom));
 copy_init(0);copy_tile(0,4,4);copy_tile(0,5,5);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,contact_step<9>,0,VectorMode::RC_custom));
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_column_step<29>,0,VectorMode::RC_custom));
 save_pair(29);
 cb_pop_front(0,6);cb_reserve_back(31,1);cb_push_back(31,1);

}
 if constexpr(lane!=1){if(pivot<32||lane==3){
 tile_regs_acquire();cb_wait_front(0,6);
 unary_bcast_init<BroadcastType::COL>(0);unary_bcast<BroadcastType::COL>(0,2,0);unary_bcast<BroadcastType::COL>(0,3,1);unary_bcast_uninit<BroadcastType::COL>(0);
 unary_bcast_init<BroadcastType::ROW>(0);unary_bcast<BroadcastType::ROW>(0,4,2);unary_bcast<BroadcastType::ROW>(0,5,3);unary_bcast_uninit<BroadcastType::ROW>(0);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_rank_step<2>,0,VectorMode::RC_custom,pivot,lane));
 copy_init(0);copy_tile(0,0,0);copy_tile(0,1,1);
 MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,dd_rank_step<5>,0,VectorMode::RC_custom,pivot,lane));
 save_pair(28);cb_pop_front(0,6);cb_reserve_back(31,1);cb_push_back(31,1);

}}
}
}
