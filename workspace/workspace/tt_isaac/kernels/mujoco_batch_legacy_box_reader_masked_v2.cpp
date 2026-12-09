// Direct native geometry -> complete C box manifold -> FP32 constraint arrays.
#include "api/dataflow/dataflow_api.h"
#include "mujoco_cbox_workspace_api.cpp"

void kernel_main() {
    const unsigned batch=get_arg_val<uint32_t>(11);
    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
    constexpr auto a5 = TensorAccessorArgs<a4.next_compile_time_args_offset()>();
    constexpr auto a6 = TensorAccessorArgs<a5.next_compile_time_args_offset()>();
    const auto position = TensorAccessor(a0, get_arg_val<uint32_t>(0));
    const auto rotation = TensorAccessor(a1, get_arg_val<uint32_t>(1));
    const auto metadata = TensorAccessor(a2, get_arg_val<uint32_t>(2));
    const auto distances = TensorAccessor(a3, get_arg_val<uint32_t>(3));
    const auto points = TensorAccessor(a4, get_arg_val<uint32_t>(4));
    const auto frames = TensorAccessor(a5, get_arg_val<uint32_t>(5));
    const auto counts = TensorAccessor(a6, get_arg_val<uint32_t>(6));
 constexpr auto group_accessor=TensorAccessorArgs<a6.next_compile_time_args_offset()>();
 const auto group_flags=TensorAccessor(group_accessor,get_arg_val<uint32_t>(7));
 const unsigned group_id=get_arg_val<uint32_t>(12);

    const uint32_t first = get_arg_val<uint32_t>(8), stride = get_arg_val<uint32_t>(9), pairs = get_arg_val<uint32_t>(10);
    cb_reserve_back(0, 8);
    const uint32_t base = get_write_ptr(0);
 cb_reserve_back(31,1);const unsigned flags_base=get_write_ptr(31);unsigned flags_env=0xffffffffu;bool environment_active=false;

    auto* input = reinterpret_cast<double*>(base);
    auto* workspace = reinterpret_cast<mujoco_cbox::Workspace*>(base + 512);
    auto* contacts = reinterpret_cast<double*>(base + 16384);
    auto* dist = reinterpret_cast<volatile float*>(base + 24576);
    auto* pos = reinterpret_cast<volatile float*>(base + 24832);
    auto* frame = reinterpret_cast<volatile float*>(base + 25472);
    auto* count = reinterpret_cast<volatile uint32_t*>(base + 27392);
    static_assert(sizeof(mujoco_cbox::Workspace) <= 9728);
    for (uint32_t task = first; task < pairs*batch; task += stride) {
        const uint32_t pair=task%pairs,env=task/pairs;
 if(env!=flags_env){noc_async_read(get_noc_addr(env,group_flags)+(group_id/8)*32,flags_base,32);noc_async_read_barrier();environment_active=reinterpret_cast<const volatile uint32_t*>(flags_base)[group_id%8]!=0;flags_env=env;}
 if(!environment_active)continue;

        noc_async_read_page(pair, metadata, base + 10240); noc_async_read_barrier();
        const auto* ids = reinterpret_cast<volatile uint32_t*>(base + 10240);
        const auto* constants = reinterpret_cast<volatile double*>(base + 10248);
        for (uint32_t body = 0; body < 2; body++) {
            const uint32_t geom = ids[body];
            noc_async_read_page(env*118+geom, position, base + 10496);
            for (uint32_t row = 0; row < 3; row++)
                noc_async_read_page(env*354+geom * 3 + row, rotation, base + 10624 + row * 128);
            noc_async_read_barrier();
            const auto* x = reinterpret_cast<volatile float*>(base + 10496);
            const uint32_t offset = body * 15;
            for (uint32_t i = 0; i < 3; i++) input[offset + i] = static_cast<double>(x[i]);
            for (uint32_t row = 0; row < 3; row++) {
                const auto* r = reinterpret_cast<volatile float*>(base + 10624 + row * 128);
                for (uint32_t col = 0; col < 3; col++) input[offset + 3 + row * 3 + col] = static_cast<double>(r[col]);
            }
            for (uint32_t i = 0; i < 3; i++) input[offset + 12 + i] = constants[body * 3 + i];
        }
        input[30] = constants[6];
        const int n = cbox_contacts_workspace(input, contacts, workspace);
        // Every unused slot is reset on EVERY call, including contact -> empty.
        for (uint32_t i = 0; i < 64; i++) dist[i] = 1.f;
        for (uint32_t i = 0; i < 160; i++) pos[i] = 0.f;
        for (uint32_t i = 0; i < 480; i++) frame[i] = 0.f;
        // Explicit local index avoids dependence on padded global row offset.
        for (uint32_t i = 0; i < 50; i++)
            for (uint32_t j = 0; j < 9; j++) frame[i * 9 + j] = (j % 4 == 0) ? 1.f : 0.f;
        for (uint32_t i = 0; i < 8; i++) count[i] = 0;
        count[0] = n; count[1] = sizeof(mujoco_cbox::Workspace);
        for (int i = 0; i < n; i++) {
            dist[i] = static_cast<float>(contacts[i * 13]);
            for (uint32_t j = 0; j < 3; j++) pos[i * 3 + j] = static_cast<float>(contacts[i * 13 + 1 + j]);
            for (uint32_t j = 0; j < 9; j++) frame[i * 9 + j] = static_cast<float>(contacts[i * 13 + 4 + j]);
        }
        noc_async_write_page(task, distances, base + 24576);
        noc_async_write_page(task, points, base + 24832);
        noc_async_write_page(task, frames, base + 25472);
        noc_async_write_page(task, counts, base + 27392);
        noc_async_write_barrier();
    }
 cb_push_back(31,1);cb_pop_front(31,1);
}
