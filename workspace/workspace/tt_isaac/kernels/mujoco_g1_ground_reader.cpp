#pragma GCC optimize ("Os", "fp-contract=off")
#include "api/dataflow/dataflow_api.h"
#include "mujoco_precision_kinematics.hpp"
#include "mujoco_g1_smooth_port.hpp"

namespace {
constexpr auto a0 = TensorAccessorArgs<0>();
constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr uint32_t block = 4096;
constexpr int stride = 14;

bool plane_sphere(double* result, const double* origin, const double* center,
                  const double* plane, const double* axis, double radius, double margin) {
    namespace fk = mujoco_precision_fk;
    double* frame = result + 5;
    const double normal[] = {plane[2], plane[5], plane[8]};
    const double offset[] = {center[0]-origin[0], center[1]-origin[1], center[2]-origin[2]};
    const double center_dist = fk::mju_dot3(offset, normal);
    if (center_dist > margin + radius) return false;
    result[0] = 1.;
    result[1] = center_dist - radius;
    const double shift = -result[1]/2 - radius;
    for (int i = 0; i < 3; ++i) {
        result[2+i] = center[i] + normal[i]*shift;
        frame[i] = normal[i];
        frame[3+i] = axis ? axis[i] : 0.;
    }
    // Same orthonormalization and default tangent as MuJoCo's mju_makeFrame.
    mujoco_precision::mju_normalize3(frame);
    if (fk::mju_dot3(frame+3, frame+3) < 0.25) {
        fk::mju_zero3(frame+3);
        frame[frame[1] < 0.5 && frame[1] > -0.5 ? 4 : 5] = 1.;
    }
    const double projection = fk::mju_dot3(frame, frame+3);
    for (int i = 0; i < 3; ++i) frame[3+i] -= frame[i]*projection;
    mujoco_precision::mju_normalize3(frame+3);
    mujoco_g1_smooth::mju_cross(frame+6, frame, frame+3);
    return true;
}
}

void kernel_main() {
    const unsigned env = get_arg_val<uint32_t>(4);
    const unsigned geometry_offset = get_arg_val<uint32_t>(5);
    const unsigned geom_count = get_arg_val<uint32_t>(6);
    const unsigned candidates = get_arg_val<uint32_t>(7);
    const auto geometry = TensorAccessor(a0, get_arg_val<uint32_t>(0));
    const auto sizes = TensorAccessor(a1, get_arg_val<uint32_t>(1));
    const auto ids = TensorAccessor(a2, get_arg_val<uint32_t>(2));
    const auto output = TensorAccessor(a3, get_arg_val<uint32_t>(3));
    constexpr int reserved = 9;
    cb_reserve_back(0, reserved);
    const uint32_t base = get_write_ptr(0);
    for (int i = 0; i < 5; ++i)
        noc_async_read_page(env*5+i, geometry, base + i*block);
    noc_async_read_page(0, sizes, base + 5*block);
    noc_async_read_page(0, ids, base + 6*block);
    noc_async_read_barrier();

    const double* pos = reinterpret_cast<double*>(base) + geometry_offset;
    const double* mat = pos + 3*geom_count;
    const auto* parameters = reinterpret_cast<double*>(base + 5*block);
    const auto* candidate = reinterpret_cast<uint32_t*>(base + 6*block);
    auto* out = reinterpret_cast<double*>(base + 7*block);
    for (int i = 0; i < 1024; ++i) out[i] = 0.;
    for (unsigned i = 0; i < candidates; ++i) {
        const unsigned id = candidate[2*i];
        const double radius = parameters[3*i], half_length = parameters[3*i+1];
        const double margin = parameters[3*i+2];
        double* slot = out + 2*i*stride;
        if (!candidate[2*i+1]) {
            plane_sphere(slot, pos, pos+3*id, mat, nullptr, radius, margin);
            continue;
        }
        const double axis[] = {mat[9*id+2], mat[9*id+5], mat[9*id+8]};
        const double* center = pos+3*id;
        double first[3], second[3];
        for (int j = 0; j < 3; ++j) {
            first[j] = center[j] + half_length*axis[j];
            second[j] = center[j] - half_length*axis[j];
        }
        if (plane_sphere(slot, pos, first, mat, axis, radius, margin)) slot += stride;
        plane_sphere(slot, pos, second, mat, axis, radius, margin);
    }
    for (int i = 0; i < 2; ++i)
        noc_async_write_page(env*2+i, output, base + (7+i)*block);
    noc_async_write_barrier();
    cb_push_back(0, reserved);
    cb_pop_front(0, reserved);
}
