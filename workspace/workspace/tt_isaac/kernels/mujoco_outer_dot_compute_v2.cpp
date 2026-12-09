#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void exact_row_sum(){
 for(unsigned face=0;face<2;face++)for(unsigned group=0;group<2;group++){
  const unsigned base=face*32+group*8;
  load_and_clear_high_bits<false>(0,InstrModLoadStore::FP32,ADDR_MOD_7,base);
  load_and_clear_high_bits<false>(1,InstrModLoadStore::FP32,ADDR_MOD_7,base+2);
  load_and_clear_high_bits<false>(2,InstrModLoadStore::FP32,ADDR_MOD_7,base+16);
  load_and_clear_high_bits<false>(3,InstrModLoadStore::FP32,ADDR_MOD_7,base+18);
  load_and_clear_high_bits<false>(4,InstrModLoadStore::FP32,ADDR_MOD_7,base+4);
  load_and_clear_high_bits<false>(5,InstrModLoadStore::FP32,ADDR_MOD_7,base+6);
  load_and_clear_high_bits<false>(6,InstrModLoadStore::FP32,ADDR_MOD_7,base+20);
  load_and_clear_high_bits<false>(7,InstrModLoadStore::FP32,ADDR_MOD_7,base+22);
  // Registers hold even/odd columns, not contiguous eight-column windows.
  TTI_SFPADD(0,p_sfpu::LCONST_1,2,0,0);
  TTI_SFPADD(4,p_sfpu::LCONST_1,6,4,0);
  TTI_SFPADD(1,p_sfpu::LCONST_1,3,3,0);
  TTI_SFPADD(5,p_sfpu::LCONST_1,7,7,0);
  horizontal_reduce<false>();
  TTI_SFPMOV(0,0,2,0);TTI_SFPMOV(0,4,6,0);
  TTI_SFPMOV(0,3,0,0);TTI_SFPMOV(0,7,4,0);
  horizontal_reduce<false>();
  TTI_SFPADD(2,p_sfpu::LCONST_1,0,0,0);
  TTI_SFPADD(6,p_sfpu::LCONST_1,4,4,0);
  TT_SFPSTORE(0,InstrModLoadStore::FP32,ADDR_MOD_7,base);
  TT_SFPSTORE(4,InstrModLoadStore::FP32,ADDR_MOD_7,base+4);
 }
}
}
#endif
void kernel_main(){
 constexpr uint32_t width=get_compile_time_arg_val(0);static_assert(width<=8);
 const uint32_t rows=get_arg_val<uint32_t>(0);compute_kernel_hw_startup(0,16);copy_init(0);
 for(uint32_t row=0;row<rows;row++){
  cb_wait_front(0,width);cb_wait_front(1,width);tile_regs_acquire();
  if constexpr(width==1){
   unary_bcast_init<BroadcastType::ROW>(0);unary_bcast<BroadcastType::ROW>(0,0,0);unary_bcast_uninit<BroadcastType::ROW>(0);copy_tile_to_dst_init_short(1);copy_tile(1,0,4);mul_binary_tile_init();mul_binary_tile(0,4,0);
  }else{
   for(uint32_t i=0;i<width/2;i++){
    unary_bcast_init<BroadcastType::ROW>(0);unary_bcast<BroadcastType::ROW>(0,i,i);unary_bcast_uninit<BroadcastType::ROW>(0);copy_tile_to_dst_init_short(1);copy_tile(1,i,4);mul_binary_tile_init();mul_binary_tile(i,4,i);
    unary_bcast_init<BroadcastType::ROW>(0);unary_bcast<BroadcastType::ROW>(0,i+width/2,5);unary_bcast_uninit<BroadcastType::ROW>(0);copy_tile_to_dst_init_short(1);copy_tile(1,i+width/2,6);mul_binary_tile_init();mul_binary_tile(5,6,5);
    add_binary_tile_init();add_binary_tile(i,5,i);
   }
   for(uint32_t half=width/4;half;half/=2){for(uint32_t i=0;i<half;i++){add_binary_tile(i,i+half,i);}}
  }
  sfpu_reduce_init<PoolType::SUM,DataFormat::Float32>();
  MATH(SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE,DST_ACCUM_MODE,exact_row_sum,0,VectorMode::RC_custom));
  tile_regs_commit();tile_regs_wait();cb_reserve_back(16,1);pack_tile(0,16);cb_push_back(16,1);
  tile_regs_release();cb_pop_front(0,width);cb_pop_front(1,width);
 }
}
