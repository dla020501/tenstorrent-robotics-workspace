#pragma GCC optimize ("Os", "fp-contract=off")
#include "api/dataflow/dataflow_api.h"
#include "mujoco_g1_smooth_port.hpp"
#include "mujoco_g1_floor_constraints.hpp"

namespace {
constexpr auto a0 = TensorAccessorArgs<0>();
constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5 = TensorAccessorArgs<a4.next_compile_time_args_offset()>();
constexpr auto a6 = TensorAccessorArgs<a5.next_compile_time_args_offset()>();
constexpr auto a7 = TensorAccessorArgs<a6.next_compile_time_args_offset()>();
constexpr auto a8 = TensorAccessorArgs<a7.next_compile_time_args_offset()>();
constexpr auto a9 = TensorAccessorArgs<a8.next_compile_time_args_offset()>();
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

void mesh_rows(g1_constraints::Row* rows, const double* contact, const int* body,
               const mujoco_g1_smooth::mjModel& m, const mujoco_g1_smooth::mjData& d,
               const double* config, const double* invweight, double dt, double impratio) {
    namespace fk = mujoco_precision_fk;
    const double* point = contact+3;
    const double* frame = contact+6;
    double jac[3][nv] = {};
    for (int side = 0; side < 2; ++side) {
        double offset[3];
        fk::mju_sub3(offset, point, d.subtree_com+3*m.body_rootid[body[side]]);
        int moving = body[side];
        while (moving && !m.body_dofnum[moving]) moving = m.body_parentid[moving];
        if (!moving) continue;
        for (int i = m.body_dofadr[moving]+m.body_dofnum[moving]-1; i >= 0; i = m.dof_parentid[i]) {
            double column[3];
            mujoco_g1_smooth::mju_cross(column, d.cdof+6*i, offset);
            for (int k = 0; k < 3; ++k)
                jac[k][i] += (side ? 1. : -1.)*(column[k]+d.cdof[6*i+3+k]);
        }
    }
    const double friction = config[0], mu = friction*sqrt(1./impratio);
    for (int i = 0; i < nv; ++i) {
        const double xyz[3] = {jac[0][i], jac[1][i], jac[2][i]};
        const double normal = fk::mju_dot3(frame, xyz);
        const double tangent1 = friction*fk::mju_dot3(frame+3, xyz);
        const double tangent2 = friction*fk::mju_dot3(frame+6, xyz);
        rows[0].jac[i] = normal + tangent1;
        rows[1].jac[i] = normal - tangent1;
        rows[2].jac[i] = normal + tangent2;
        rows[3].jac[i] = normal - tangent2;
    }
    const double tran = invweight[body[0]]+invweight[body[1]];
    for (int edge = 0; edge < 4; ++edge)
        g1_constraints::parameters(rows[edge], config+1, contact[2], 0.,
                                  tran+friction*friction*tran, dt, d.qvel, 0., 2.*mu*mu);
}
}

void kernel_main() {
    const unsigned env = get_arg_val<uint32_t>(10);
    const int ngeom = get_arg_val<uint32_t>(11);
    const int floor_count = get_arg_val<uint32_t>(12);
    const bool reset = get_arg_val<uint32_t>(13);
    const bool mesh_enabled = get_arg_val<uint32_t>(14);
    const auto state = TensorAccessor(a0, get_arg_val<uint32_t>(0));
    const auto commands = TensorAccessor(a1, get_arg_val<uint32_t>(1));
    const auto fk_real = TensorAccessor(a2, get_arg_val<uint32_t>(2));
    const auto fk_integer = TensorAccessor(a3, get_arg_val<uint32_t>(3));
    const auto real = TensorAccessor(a4, get_arg_val<uint32_t>(4));
    const auto integer = TensorAccessor(a5, get_arg_val<uint32_t>(5));
    const auto conreal = TensorAccessor(a6, get_arg_val<uint32_t>(6));
    const auto conint = TensorAccessor(a7, get_arg_val<uint32_t>(7));
    const auto mesh = TensorAccessor(a8, get_arg_val<uint32_t>(8));
    const auto result = TensorAccessor(a9, get_arg_val<uint32_t>(9));

    constexpr int reserved = 42;
    cb_reserve_back(0, reserved);
    const uint32_t base = get_write_ptr(0);
    noc_async_read_page(env, state, base);
    noc_async_read_page(env, commands, base + 1024);
    noc_async_read_page(0, fk_real, base + block);
    noc_async_read_page(1, fk_real, base + 2*block);
    noc_async_read_page(2, fk_real, base + 3*block);
    noc_async_read_page(0, fk_integer, base + 4*block);
    noc_async_read_page(0, real, base + 5*block);
    noc_async_read_page(0, integer, base + 6*block);
    for (int i = 0; i < 3; ++i)
        noc_async_read_page(i, conreal, base + (7+i)*block);
    noc_async_read_page(0, conint, base + 10*block);
    noc_async_read_page(env, result, base + 40*block);
    if (mesh_enabled) noc_async_read_page(env, mesh, base + 41*block);
    noc_async_read_barrier();

    namespace fk = mujoco_precision_fk;
    namespace smooth = mujoco_g1_smooth;
    auto* qpos = reinterpret_cast<double*>(base);
    auto* input = reinterpret_cast<double*>(base + 1024);
    auto* model_real = reinterpret_cast<double*>(base + block);
    auto* joints = reinterpret_cast<int*>(base + 4*block);
    auto* kr = model_real + 1 + nv;
    auto* ki = joints + 3*njnt;
    auto* r = reinterpret_cast<double*>(base + 5*block);
    auto* ids = reinterpret_cast<int*>(base + 6*block);
    auto* params = reinterpret_cast<double*>(base + 7*block);
    auto* cids = reinterpret_cast<int*>(base + 10*block);
    auto* fk_mem = reinterpret_cast<double*>(base + 11*block);
    auto* work = reinterpret_cast<double*>(base + 16*block);
    auto* out = reinterpret_cast<double*>(base + 40*block);
    auto& constraints = *reinterpret_cast<g1_constraints::Work*>(base + 21*block);
    static_assert(sizeof(g1_constraints::Work) <= 19*block);

    fk::mjModel kmodel{
        nbody, 0, ngeom,
        take(kr, 3*nbody), take(kr, 4*nbody), take(kr, 3*nbody), take(kr, 4*nbody),
        take(kr, 3*njnt), take(kr, 3*njnt), take(kr, nq),
        take(kr, 3*ngeom), take(kr, 4*ngeom), nullptr, nullptr,
        take(ki, nbody), take(ki, nbody), take(ki, nbody), take(ki, nbody), take(ki, nbody),
        take(ki, njnt), take(ki, njnt), take(ki, ngeom), take(ki, ngeom), nullptr, nullptr,
    };
    fk::mjData kdata{
        0, qpos, take(fk_mem, 3*nbody), take(fk_mem, 4*nbody), take(fk_mem, 9*nbody),
        take(fk_mem, 3*nbody), take(fk_mem, 9*nbody), take(fk_mem, 3*njnt), take(fk_mem, 3*njnt),
        take(fk_mem, 3*ngeom), take(fk_mem, 9*ngeom), nullptr, nullptr,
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

    double force[nv];
    double warm[nv];
    for (int i = 0; i < nv; ++i) warm[i] = reset ? 0. : out[i];
    for (int i = 0; i < nv; ++i) {
        force[i] = -damping[i]*d.qvel[i] - bias[i];
    }
    for (int i = 0; i < nu; ++i) {
        const int j = joint[i];
        double f = control_limited[i] ? clip(input[i], control_range+2*i) : input[i];
        if (joint_force_limited[j]) f = clip(f, joint_force_range+2*j);
        force[m.jnt_dofadr[j]] += f;
    }
    double* mass = constraints.mass;
    for (int i = 0; i < nv*nv; ++i) mass[i] = 0.;
    for (int i = 0; i < nv; ++i) {
        int row = m.dof_Madr[i];
        for (int j = i; j >= 0; j = m.dof_parentid[j])
            mass[i*nv+j] = mass[j*nv+i] = d.qM[row++];
    }

    const double dt = model_real[0], impratio = params[0];
    const double* friction = params+1;
    const double* limits = friction+9*nv;
    const double* shapes = limits+10*njnt;
    const double* mesh_config = shapes+14*floor_count;
    const int* geom_body = cids+njnt+4*floor_count;
    int count = 0, contacts = 0, status = 0;
    for (int i = 0; i < nv; ++i) {
        const double* p = friction+9*i;
        if (p[0] <= 0.) continue;
        auto& row = constraints.rows[count++];
        fk::mju_zero(row.jac, nv);
        row.jac[i] = 1.;
        g1_constraints::parameters(row, p+2, 0., 0., p[1], dt, d.qvel, p[0]);
    }
    for (int j = 1; j < njnt; ++j) {
        const double* p = limits+10*j;
        if (!cids[j]) continue;
        for (int side = -1; side < 2; side += 2) {
            const double distance = side*(p[(side+1)/2]-qpos[joints[3*j+1]]);
            if (distance >= p[2]) continue;
            const int i = m.jnt_dofadr[j];
            auto& row = constraints.rows[count++];
            fk::mju_zero(row.jac, nv);
            row.jac[i] = -side;
            g1_constraints::parameters(row, p+3, distance, p[2], friction[9*i+1], dt, d.qvel, 0.);
        }
    }
    for (int i = 0; i < floor_count; ++i) {
        const int* indices = cids+njnt+4*i;
        const int geom = indices[0], body = indices[1], last_dof = indices[2], capsule = indices[3];
        const double* p = shapes+14*i;
        const double radius = p[12], half_length = p[13];
        const double* pos = kdata.geom_xpos+3*geom;
        const double* mat = kdata.geom_xmat+9*geom;
        const double axis[3] = {mat[2], mat[5], mat[8]};
        for (int end = 0; end < (capsule ? 2 : 1); ++end) {
            const double sign = end ? -1. : 1.;
            double center[3];
            for (int k = 0; k < 3; ++k)
                center[k] = pos[k] + (capsule ? sign*half_length*axis[k] : 0.);
            g1_constraints::Contact c;
            if (!g1_constraints::collide_floor(c, kdata.geom_xpos, kdata.geom_xmat, center,
                                               capsule ? axis : nullptr, radius, p[0])) continue;
            ++contacts;
            if (c.distance >= p[1]) continue;
            if (count + 4 > g1_constraints::max_rows) { status = -4; break; }
            g1_constraints::floor_rows(constraints.rows+count, c, last_dof, m.dof_parentid,
                                      d.subtree_com+3*m.body_rootid[body], d.cdof, d.qvel, p, dt, impratio);
            count += 4;
        }
        if (status) break;
    }
    int mesh_contacts = 0;
    if (mesh_enabled && !status) {
        const auto* mesh_output = reinterpret_cast<const double*>(base+41*block);
        mesh_contacts = static_cast<int>(mesh_output[1]);
        if (mesh_output[0] != 0. || mesh_contacts < 0 || mesh_contacts > 33) status = -6;
        else if (count+4*mesh_contacts > g1_constraints::max_rows) status = -4;
        else {
            for (int i = 0; i < mesh_contacts; ++i) {
                const double* contact = mesh_output+3+15*i;
                const int bodies[2] = {geom_body[static_cast<int>(contact[0])],
                                       geom_body[static_cast<int>(contact[1])]};
                mesh_rows(constraints.rows+count, contact, bodies, m, d, mesh_config,
                          mesh_config+8, dt, impratio);
                count += 4;
            }
            contacts += mesh_contacts;
        }
    }
    double stationarity = 0.;
    int iterations = status ? status : g1_constraints::solve(constraints, count, force, out, warm, stationarity);
    out[2*nv] = contacts;
    out[2*nv+1] = iterations;
    out[2*nv+2] = stationarity;
    out[2*nv+3] = count;
    out[2*nv+4] = mesh_contacts;
    if (iterations >= 0) {
        fk::mju_copy(out + nv, constraints.reaction, nv);
        const double* acceleration = out;
        bool damped = false;
        for (int i = 0; i < nv; ++i) damped |= damping[i] > 0.;
        double final_acceleration[nv];
        if (damped) {
            for (int i = 0; i < nv; ++i) {
                final_acceleration[i] = force[i] + constraints.reaction[i];
                mass[i*nv+i] += dt*damping[i];
            }
            if (mujoco_precision_implicit::mju_cholFactor(mass, nv, mujoco_precision::mjMINVAL) != nv)
                out[2*nv+1] = -5.;
            else
                mujoco_precision_implicit::mju_cholSolve(final_acceleration, mass, final_acceleration, nv);
            acceleration = final_acceleration;
        }
        if (out[2*nv+1] >= 0.) {
            double* velocity = qpos+nq;
            for (int i = 0; i < nv; ++i) velocity[i] += dt*acceleration[i];
            mujoco_precision::integrate_pos(njnt, joints, qpos, velocity, dt);
            qpos[nq+nv] += dt;
            noc_async_write_page(env, state, base);
        }
    }
    noc_async_write_page(env, result, base + 40*block);
    noc_async_write_barrier();
    cb_push_back(0, reserved);
    cb_pop_front(0, reserved);
}
