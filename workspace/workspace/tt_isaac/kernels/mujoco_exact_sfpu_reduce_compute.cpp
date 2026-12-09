#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void balanced_row_replay(){
 // Preserve the original halving tree: (0+16)+(8+24), then lanes 4/2/1.
 lltt::record(0,6);
 TTI_SFPADD(p_sfpu::LREG0,p_sfpu::LCONST_1,p_sfpu::LREG2,p_sfpu::LREG0,0);
 TTI_SFPADD(p_sfpu::LREG4,p_sfpu::LCONST_1,p_sfpu::LREG6,p_sfpu::LREG4,0);
 TTI_SFPADD(p_sfpu::LREG1,p_sfpu::LCONST_1,p_sfpu::LREG3,p_sfpu::LREG1,0);
 TTI_SFPADD(p_sfpu::LREG5,p_sfpu::LCONST_1,p_sfpu::LREG7,p_sfpu::LREG5,0);
 TTI_SFPADD(p_sfpu::LREG0,p_sfpu::LCONST_1,p_sfpu::LREG1,p_sfpu::LREG0,0);
 TTI_SFPADD(p_sfpu::LREG4,p_sfpu::LCONST_1,p_sfpu::LREG5,p_sfpu::LREG4,0);
}
}
#endif
void kernel_main(){
 constexpr uint32_t width=get_compile_time_arg_val(0);static_assert(width<=8);
 const uint32_t rows=get_arg_val<uint32_t>(0);
 compute_kernel_hw_startup(0,16);copy_init(0);
 for(uint32_t row=0;row<rows;row++){
  cb_wait_front(0,width);tile_regs_acquire();
  copy_tile_to_dst_init_short(0);
  for(uint32_t tile=0;tile<width;tile++)copy_tile(0,tile,tile);
  add_binary_tile_init();
  for(uint32_t half=width/2;half;half/=2)
   for(uint32_t tile=0;tile<half;tile++)add_binary_tile(tile,tile+half,tile);
  sfpu_reduce_init<PoolType::SUM,DataFormat::Float32>();
  MATH(ckernel::sfpu::balanced_row_replay());
  sfpu_reduce<PoolType::SUM,DataFormat::Float32,ReduceDim::REDUCE_ROW>(0,1,1);
  tile_regs_commit();tile_regs_wait();cb_reserve_back(16,1);pack_tile(0,16);cb_push_back(16,1);
  tile_regs_release();cb_pop_front(0,width);
 }
}
