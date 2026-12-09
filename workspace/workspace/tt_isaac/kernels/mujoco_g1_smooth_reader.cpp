#pragma GCC optimize ("Os", "fp-contract=off")
#include "api/dataflow/dataflow_api.h"
#include "mujoco_g1_smooth_port.hpp"

namespace {
constexpr auto a0 = TensorAccessorArgs<0>();
constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5 = TensorAccessorArgs<a4.next_compile_time_args_offset()>();
constexpr auto a6 = TensorAccessorArgs<a5.next_compile_time_args_offset()>();
constexpr int nq = 36, nv = 35, nu = 29, nbody = 31, njnt = 30, nM = 341;
constexpr uint32_t block = 4096;

template<class T> T* take(T*& cursor, int count) {
    T* result = cursor;
    cursor += count;
    return result;
}

double clip(double x, const double* limits) {
    return x < limits[0] ? limits[0] : x > limits[1] ? limits[1] : x;
}
}

void kernel_main() {
    const unsigned env = get_arg_val<uint32_t>(7);
    const auto state = TensorAccessor(a0, get_arg_val<uint32_t>(0));
    const auto commands = TensorAccessor(a1, get_arg_val<uint32_t>(1));
    const auto fk_real = TensorAccessor(a2, get_arg_val<uint32_t>(2));
    const auto fk_integer = TensorAccessor(a3, get_arg_val<uint32_t>(3));
    const auto real = TensorAccessor(a4, get_arg_val<uint32_t>(4));
    const auto integer = TensorAccessor(a5, get_arg_val<uint32_t>(5));
    const auto result = TensorAccessor(a6, get_arg_val<uint32_t>(6));

    constexpr int reserved = 19;
    cb_reserve_back(0, reserved);
    const uint32_t base = get_write_ptr(0);
    noc_async_read_page(env, state, base);
    noc_async_read_page(env, commands, base + 1024);
    noc_async_read_page(0, fk_real, base + block);
    noc_async_read_page(1, fk_real, base + 2*block);
    noc_async_read_page(0, fk_integer, base + 3*block);
    noc_async_read_page(0, real, base + 4*block);
    noc_async_read_page(0, integer, base + 5*block);
    noc_async_read_barrier();

    namespace fk = mujoco_precision_fk;
    namespace smooth = mujoco_g1_smooth;
    auto* qpos = reinterpret_cast<double*>(base);
    auto* input = reinterpret_cast<double*>(base + 1024);
    auto* kr = reinterpret_cast<double*>(base + block) + 1 + nv;
    auto* ki = reinterpret_cast<int*>(base + 3*block) + 3*njnt;
    auto* r = reinterpret_cast<double*>(base + 4*block);
    auto* ids = reinterpret_cast<int*>(base + 5*block);
    auto* fk_mem = reinterpret_cast<double*>(base + 6*block);
    auto* work = reinterpret_cast<double*>(base + 10*block);
    auto* out = reinterpret_cast<double*>(base + 16*block);

    fk::mjModel kmodel{
        nbody, 0, 0,
        take(kr, 3*nbody), take(kr, 4*nbody), take(kr, 3*nbody), take(kr, 4*nbody),
        take(kr, 3*njnt), take(kr, 3*njnt), take(kr, nq),
        nullptr, nullptr, nullptr, nullptr,
        take(ki, nbody), take(ki, nbody), take(ki, nbody), take(ki, nbody), take(ki, nbody),
        take(ki, njnt), take(ki, njnt), nullptr, nullptr, nullptr, nullptr,
    };
    fk::mjData kdata{
        0, qpos, take(fk_mem, 3*nbody), take(fk_mem, 4*nbody), take(fk_mem, 9*nbody),
        take(fk_mem, 3*nbody), take(fk_mem, 9*nbody), take(fk_mem, 3*njnt), take(fk_mem, 3*njnt),
        nullptr, nullptr, nullptr, nullptr,
    };
    // mj_kinematics does not write the world's inertial position.
    fk::mju_zero(kdata.xipos, 3);
    fk::mj_kinematics(&kmodel, &kdata);
    smooth::mjModel m{
        nbody, njnt, nv, nM, {take(r, 3)},
        take(r, nbody), take(r, 3*nbody), take(r, nv), take(r, nv),
        kmodel.body_parentid, take(ids, nbody), take(ids, nbody), take(ids, nbody),
        kmodel.jnt_type, take(ids, njnt), take(ids, njnt), take(ids, nv), take(ids, nv),
        take(ids, nv), take(ids, nv), take(ids, nv),
    };
    const double* damping = take(r, nv);
    const double* control_range = take(r, 2*nu);
    const double* joint_force_range = take(r, 2*njnt);
    const int* control_limited = take(ids, nu);
    const int* joint_force_limited = take(ids, njnt);
    const int* joint = take(ids, nu);
    smooth::mjData d{
        kdata.xipos, kdata.ximat, kdata.xmat, kdata.xanchor, kdata.xaxis,
        take(work, 3*nbody), take(work, 10*nbody), take(work, 6*nv), take(work, 10*nbody),
        take(work, nM), take(work, 6*nbody), take(work, 6*nv), qpos + nq, out,
        nullptr,
    };
    auto* bias = take(work, nv);
    d.stack = work;
    smooth::mj_comPos(&m, &d);
    smooth::mj_crb(&m, &d);
    smooth::mj_comVel(&m, &d);
    smooth::mj_rne(&m, &d, 0, bias);

    double* force = out + nv;
    double* constraint = out + 2*nv;
    double* mass = out + 3*nv;
    for (int i = 0; i < nv; ++i) {
        force[i] = -damping[i]*d.qvel[i] - bias[i];
        constraint[i] = input[nu+i];
    }
    for (int i = 0; i < nu; ++i) {
        const int j = joint[i];
        double f = control_limited[i] ? clip(input[i], control_range+2*i) : input[i];
        if (joint_force_limited[j]) f = clip(f, joint_force_range+2*j);
        force[m.jnt_dofadr[j]] += f;
    }
    for (int i = 0; i < nv*nv; ++i) mass[i] = 0.;
    for (int i = 0; i < nv; ++i) {
        int row = m.dof_Madr[i];
        for (int j = i; j >= 0; j = m.dof_parentid[j])
            mass[i*nv+j] = mass[j*nv+i] = d.qM[row++];
    }

    // Euler with damping factors its own effective matrix; otherwise supply
    // qacc = M^-1 (qfrc_smooth + qfrc_constraint) to the integration stage.
    if (get_arg_val<uint32_t>(8)) {
        for (int i = 0; i < nv; ++i) out[i] = 0.;
    } else {
        auto* factor = d.stack;
        fk::mju_copy(factor, mass, nv*nv);
        for (int i = 0; i < nv; ++i) out[i] = force[i] + constraint[i];
        const int rank = mujoco_precision_implicit::mju_cholFactor(factor, nv, mujoco_precision::mjMINVAL);
        if (rank == nv)
            mujoco_precision_implicit::mju_cholSolve(out, factor, out, nv);
        else
            for (int i = 0; i < nv; ++i) out[i] = NAN;
    }
    for (int i = 3*nv+nv*nv; i < 1536; ++i) out[i] = 0.;
    for (int i = 0; i < 3; ++i)
        noc_async_write_page(env*3+i, result, base + (16+i)*block);
    noc_async_write_barrier();
    cb_push_back(0, reserved);
    cb_pop_front(0, reserved);
}
