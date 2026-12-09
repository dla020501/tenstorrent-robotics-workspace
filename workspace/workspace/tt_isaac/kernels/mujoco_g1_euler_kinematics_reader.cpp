#pragma GCC optimize ("Os", "fp-contract=off")
#include "api/dataflow/dataflow_api.h"
#include "mujoco_precision_implicit.hpp"
#include "mujoco_precision_kinematics.hpp"

namespace {
constexpr auto a0 = TensorAccessorArgs<0>();
constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr int nq = 36, nv = 35, njnt = 30;
constexpr uint32_t block = 4096;
constexpr int real_pages = 3, output_pages = 5;

template<class T> T* take(T*& cursor, int count) {
    T* address = cursor;
    cursor += count;
    return address;
}

void kinematics(double* real, int* integer, const double* qpos, int nbody,
                int ngeom, int nsite, double* out) {
    namespace fk = mujoco_precision_fk;
    fk::mjModel model{
        nbody, nsite, ngeom,
        take(real, 3*nbody), take(real, 4*nbody), take(real, 3*nbody), take(real, 4*nbody),
        take(real, 3*njnt), take(real, 3*njnt), take(real, nq),
        take(real, 3*ngeom), take(real, 4*ngeom), take(real, 3*nsite), take(real, 4*nsite),
        take(integer, nbody), take(integer, nbody), take(integer, nbody), take(integer, nbody),
        take(integer, nbody), take(integer, njnt), take(integer, njnt),
        take(integer, ngeom), take(integer, ngeom), take(integer, nsite), take(integer, nsite),
    };
    double* cursor = out + 1;
    fk::mjData data{
        0, take(cursor, nq), take(cursor, 3*nbody), take(cursor, 4*nbody),
        take(cursor, 9*nbody), take(cursor, 3*nbody), take(cursor, 9*nbody),
        take(cursor, 3*njnt), take(cursor, 3*njnt), take(cursor, 3*ngeom),
        take(cursor, 9*ngeom), take(cursor, 3*nsite), take(cursor, 9*nsite),
    };
    for (int i = 0; i < nq; ++i) data.qpos[i] = qpos[i];
    fk::mj_kinematics(&model, &data);
    out[0] = data.error;
}
}

void kernel_main() {
    const uint32_t env = get_arg_val<uint32_t>(5);
    const int nbody = get_arg_val<uint32_t>(6), ngeom = get_arg_val<uint32_t>(7);
    const int nsite = get_arg_val<uint32_t>(8);
    const bool damping = get_arg_val<uint32_t>(9);
    const auto state = TensorAccessor(a0, get_arg_val<uint32_t>(0));
    const auto input = TensorAccessor(a1, get_arg_val<uint32_t>(1));
    const auto real = TensorAccessor(a2, get_arg_val<uint32_t>(2));
    const auto integer = TensorAccessor(a3, get_arg_val<uint32_t>(3));
    const auto output = TensorAccessor(a4, get_arg_val<uint32_t>(4));
    constexpr int input_pages = 3, reserved = 1 + input_pages + real_pages + 1 + output_pages;
    cb_reserve_back(0, reserved);
    const uint32_t base = get_write_ptr(0);
    const uint32_t input_addr = base + block, real_addr = base + 4*block;
    const uint32_t int_addr = base + 7*block, out_addr = base + 8*block;
    noc_async_read_page(env, state, base);
    for (int page = 0; page < input_pages; ++page)
        noc_async_read_page(env*input_pages + page, input, input_addr + page*block);
    for (int page = 0; page < real_pages; ++page)
        noc_async_read_page(page, real, real_addr + page*block);
    noc_async_read_page(0, integer, int_addr);
    noc_async_read_barrier();

    auto* raw = reinterpret_cast<double*>(base);
    auto* dynamics = reinterpret_cast<double*>(input_addr);
    auto* parameters = reinterpret_cast<double*>(real_addr);
    auto* metadata = reinterpret_cast<int*>(int_addr);
    auto* out = reinterpret_cast<double*>(out_addr);
    for (uint32_t i = 0; i < output_pages*block/sizeof(double); ++i) out[i] = 0.;
    const double dt = parameters[0];
    const double* dof_damping = parameters + 1;
    double* acceleration = dynamics;
    int rank = nv;
    if (damping) {
        double* mass = dynamics + 3*nv;
        for (int i = 0; i < nv; ++i) {
            mass[i*nv+i] += dt * dof_damping[i];
            acceleration[i] = dynamics[nv+i] + dynamics[2*nv+i];
        }
        // Same Euler damping system as mj_Euler, factored here in dense FP64.
        rank = mujoco_precision_implicit::mju_cholFactor(mass, nv, mujoco_precision::mjMINVAL);
        if (rank == nv)
            mujoco_precision_implicit::mju_cholSolve(acceleration, mass, acceleration, nv);
    }

    if (rank == nv) {
        double* velocity = raw + nq;
        for (int i = 0; i < nv; ++i) velocity[i] += dt * acceleration[i];
        mujoco_precision::integrate_pos(njnt, metadata, raw, velocity, dt);
        raw[nq+nv] += dt;
        kinematics(parameters + 1 + nv, metadata + 3*njnt, raw, nbody, ngeom, nsite, out);
        if (out[0] == 0.) noc_async_write_page(env, state, base);
    } else {
        out[0] = 2.;
    }
    for (int page = 0; page < output_pages; ++page)
        noc_async_write_page(env*output_pages + page, output, out_addr + page*block);
    noc_async_write_barrier();
    cb_push_back(0, reserved);
    cb_pop_front(0, reserved);
}
