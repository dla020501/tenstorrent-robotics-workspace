#pragma GCC optimize ("Os", "fp-contract=off")
#include "api/dataflow/dataflow_api.h"
#include "mujoco_precision_kinematics.hpp"
#include "mujoco_nativeccd_device_api.cpp"

namespace {
constexpr uint32_t block = 4096;
constexpr int njnt = 30, nq = 36, nv = 35, nbody = 31;
constexpr auto a0 = TensorAccessorArgs<0>();
constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
constexpr auto a5 = TensorAccessorArgs<a4.next_compile_time_args_offset()>();
constexpr auto a6 = TensorAccessorArgs<a5.next_compile_time_args_offset()>();

template<class T> T* take(T*& cursor, int count) {
    T* result = cursor;
    cursor += count;
    return result;
}

int mesh_contact(native_ccd::Workspace& w, const double* pos, const double* mat,
                 const int* geom, const int* vertices, const int* vertex_indices,
                 const int* graph_indices, uint32_t storage, double tolerance, int max_iter,
                 double* out) {
    namespace ccd = native_ccd;
    w.model = {};
    w.data = {};
    w.warnings = 0;
    for (int i = 0; i < 2; ++i) {
        mujoco_precision_fk::mju_copy(w.position+3*i, pos+3*geom[i], 3);
        mujoco_precision_fk::mju_copy(w.rotation+9*i, mat+9*geom[i], 9);
        w.dataid[i] = i;
        w.vertnum[i] = vertices[i];
        w.vertadr[i] = vertex_indices[i];
        w.graphadr[i] = graph_indices[i];
    }
    w.data.geom_xpos = w.position;
    w.data.geom_xmat = w.rotation;
    w.model.geom_dataid = w.dataid;
    w.model.geom_size = w.sizes;
    w.model.mesh_vert = reinterpret_cast<float*>(storage);
    w.model.mesh_vertadr = w.vertadr;
    w.model.mesh_vertnum = w.vertnum;
    w.model.mesh_graph = reinterpret_cast<int*>(storage);
    w.model.mesh_graphadr = w.graphadr;
    for (int i = 0; i < 2; ++i) {
        auto& object = w.objects[i];
        object = {};
        object.model = &w.model;
        object.data = &w.data;
        object.geom = i;
        object.geom_type = ccd::mjGEOM_MESH;
        object.vertindex = object.meshindex = object.flex = object.elem = object.vert = -1;
        object.rotate[0] = 1.;
        object.center = ccd::center;
        object.support = w.graphadr[i] >= 0 && w.vertnum[i] >= 10 ? ccd::hillclimbSupport : ccd::meshSupport;
        object.warnings = &w.warnings;
    }
    ccd::mjCCDConfig config{max_iter, tolerance, 1, 0, nullptr, nullptr, nullptr};
    const double distance = ccd::mjc_ccd(&config, &w.status, w.objects, w.objects+1, &w);
    if (distance >= 0.) return 0;
    if (w.status.nx != 1) return -1;
    out[0] = geom[0];
    out[1] = geom[1];
    out[2] = distance;
    for (int i = 0; i < 3; ++i) {
        out[3+i] = 0.5*(w.status.x1[i]+w.status.x2[i]);
        out[6+i] = w.status.x1[i]-w.status.x2[i];
    }
    mujoco_precision::mju_normalize3(out+6);
    for (int i = 9; i < 15; ++i) out[i] = 0.;
    mujoco_cbox::make_frame(out+6);
    return 1;
}
}

void kernel_main() {
    const unsigned env = get_arg_val<uint32_t>(7);
    const int ngeom = get_arg_val<uint32_t>(8), pair_count = get_arg_val<uint32_t>(9);
    const unsigned mesh_pages = get_arg_val<uint32_t>(10);
    const int max_iter = get_arg_val<uint32_t>(11);
    const auto state = TensorAccessor(a0, get_arg_val<uint32_t>(0));
    const auto real = TensorAccessor(a1, get_arg_val<uint32_t>(1));
    const auto integer = TensorAccessor(a2, get_arg_val<uint32_t>(2));
    const auto pairs = TensorAccessor(a3, get_arg_val<uint32_t>(3));
    const auto bounds = TensorAccessor(a4, get_arg_val<uint32_t>(4));
    const auto assets = TensorAccessor(a5, get_arg_val<uint32_t>(5));
    const auto result = TensorAccessor(a6, get_arg_val<uint32_t>(6));
    constexpr unsigned workspace_pages = 32;
    constexpr unsigned asset_start = 16 + workspace_pages;
    static_assert(sizeof(native_ccd::Workspace) <= workspace_pages*block);
    cb_reserve_back(0, asset_start + 2*mesh_pages);
    const uint32_t base = get_write_ptr(0);
    noc_async_read_page(env, state, base);
    for (int p = 0; p < 3; ++p) noc_async_read_page(p, real, base + (1+p)*block);
    noc_async_read_page(0, integer, base + 4*block);
    for (int p = 0; p < 3; ++p) noc_async_read_page(p, pairs, base + (5+p)*block);
    for (int p = 0; p < 2; ++p) noc_async_read_page(p, bounds, base + (8+p)*block);
    noc_async_read_barrier();
    namespace fk = mujoco_precision_fk;
    double* r = reinterpret_cast<double*>(base+block) + 1 + nv;
    int* ids = reinterpret_cast<int*>(base+4*block) + 3*njnt;
    const auto* meta = reinterpret_cast<int*>(base+5*block);
    const auto* box = reinterpret_cast<double*>(base+8*block);
    auto* scratch = reinterpret_cast<double*>(base+10*block);
    auto* output = reinterpret_cast<double*>(base+15*block);
    auto& workspace = *reinterpret_cast<native_ccd::Workspace*>(base+16*block);
    const uint32_t storage = base+asset_start*block;
    fk::mjModel m{
        nbody, 0, ngeom, take(r, 3*nbody), take(r, 4*nbody), take(r, 3*nbody), take(r, 4*nbody),
        take(r, 3*njnt), take(r, 3*njnt), take(r, nq), take(r, 3*ngeom), take(r, 4*ngeom), nullptr, nullptr,
        take(ids, nbody), take(ids, nbody), take(ids, nbody), take(ids, nbody), take(ids, nbody),
        take(ids, njnt), take(ids, njnt), take(ids, ngeom), take(ids, ngeom), nullptr, nullptr,
    };
    fk::mjData d{
        0, reinterpret_cast<double*>(base), take(scratch, 3*nbody), take(scratch, 4*nbody),
        take(scratch, 9*nbody), take(scratch, 3*nbody), take(scratch, 9*nbody),
        take(scratch, 3*njnt), take(scratch, 3*njnt), take(scratch, 3*ngeom), take(scratch, 9*ngeom),
        nullptr, nullptr,
    };
    fk::mj_kinematics(&m, &d);
    auto* world_aabb = scratch;
    for (int i = 0; i < ngeom; ++i) {
        const double* mat = d.geom_xmat+9*i;
        for (int k = 0; k < 3; ++k) {
            world_aabb[6*i+k] = d.geom_xpos[3*i+k];
            world_aabb[6*i+3+k] = 0.;
            for (int j = 0; j < 3; ++j) {
                world_aabb[6*i+k] += mat[3*k+j]*box[6*i+j];
                world_aabb[6*i+3+k] += fabs(mat[3*k+j])*box[6*i+3+j];
            }
        }
    }
    for (int i = 0; i < 512; ++i) output[i] = 0.;
    int contacts = 0, error = d.error, tests = 0;
    for (int p = 0; !error && p < pair_count; ++p) {
        const int* pair = meta+10*p;
        const int geom[2] = {pair[0], pair[1]};
        const double* a = world_aabb+6*geom[0];
        const double* b = world_aabb+6*geom[1];
        if (fabs(a[0]-b[0]) > a[3]+b[3]+1e-12 || fabs(a[1]-b[1]) > a[4]+b[4]+1e-12
                || fabs(a[2]-b[2]) > a[5]+b[5]+1e-12) continue;
        if (contacts == 33) { error = -2; break; }
        int vertices[2], vertex_indices[2], graph_indices[2];
        for (int i = 0; i < 2; ++i) {
            const int* info = pair+2+4*i;
            const unsigned offset = i*mesh_pages*block;
            for (int page = 0; page < info[1]; ++page)
                noc_async_read_page(info[0]+page, assets, storage+offset+page*block);
            vertices[i] = info[2];
            vertex_indices[i] = offset/12;
            graph_indices[i] = info[3] < 0 ? -1 : offset/4 + info[3];
        }
        noc_async_read_barrier();
        ++tests;
        const int n = mesh_contact(workspace, d.geom_xpos, d.geom_xmat, geom, vertices,
                                   vertex_indices, graph_indices, storage, box[6*ngeom],
                                   max_iter, output+3+15*contacts);
        if (n < 0) error = n;
        else contacts += n;
    }
    output[0] = error;
    output[1] = contacts;
    output[2] = tests;
    noc_async_write_page(env, result, base+15*block);
    noc_async_write_barrier();
    cb_push_back(0, asset_start + 2*mesh_pages);
    cb_pop_front(0, asset_start + 2*mesh_pages);
}
