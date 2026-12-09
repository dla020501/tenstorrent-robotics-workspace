#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {
inline void prismatic_face(uint32_t qi, uint32_t wi, uint32_t ai) {
    const float negative_k = Converter::as_float(get_compile_time_arg_val(0));
    const float damping = Converter::as_float(get_compile_time_arg_val(1));
    const float force = Converter::as_float(get_compile_time_arg_val(2));
    const float dt_mass = Converter::as_float(get_compile_time_arg_val(3));
    const float dt = Converter::as_float(get_compile_time_arg_val(4));
    const float limit = Converter::as_float(get_compile_time_arg_val(5));
    constexpr uint32_t steps = get_compile_time_arg_val(6);
    for (uint32_t i = 0; i < 8; ++i) {
        sfpi::vFloat q = sfpi::dst_reg[qi*32+i];
        sfpi::vFloat w = sfpi::dst_reg[wi*32+i];
        for (uint32_t step = 0; step < steps; ++step) {
            sfpi::vFloat spring = q*negative_k;
            sfpi::vFloat external = spring+force;
            sfpi::vFloat drag = w*damping;
            sfpi::vFloat net = external-drag;
            sfpi::vFloat dw = net*dt_mass;
            w = w+dw;
            sfpi::vFloat dq = w*dt;
            q = q+dq;
            v_if(q >= limit) {
                v_if(w > 0.0f) { w = 0.0f; } v_endif;
            } v_endif;
            v_if(q <= -limit) {
                v_if(w < 0.0f) { w = 0.0f; } v_endif;
            } v_endif;
            v_if(q > limit) { q = limit; } v_endif;
            v_if(q < -limit) { q = -limit; } v_endif;
        }
        sfpi::dst_reg[qi*32+i] = q;
        sfpi::dst_reg[wi*32+i] = w;
        sfpi::dst_reg[ai*32+i] = sfpi::vFloat(sfpi::dst_reg[ai*32+i])+q;
    }
}
}
#endif

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    add_binary_tile_init();
    cb_wait_front(0, 1); cb_wait_front(1, 1); cb_wait_front(2, 1);
    tile_regs_acquire();
    copy_tile(0, 0, 0); copy_tile(1, 0, 1); copy_tile(2, 0, 2);
    MATH(SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(
        DST_SYNC_MODE, DST_ACCUM_MODE, prismatic_face, 0, 1, 2, VectorMode::RC));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(16, 1); cb_reserve_back(17, 1); cb_reserve_back(18, 1);
    pack_tile(0, 16); pack_tile(1, 17); pack_tile(2, 18);
    cb_push_back(16, 1); cb_push_back(17, 1); cb_push_back(18, 1);
    cb_pop_front(0, 1); cb_pop_front(1, 1); cb_pop_front(2, 1);
    tile_regs_release();
}
