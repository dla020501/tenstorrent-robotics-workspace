#pragma GCC optimize ("Os", "fp-contract=off")
// Complete original convex collision, software FP64 on device scalar RISC.
#include "api/dataflow/dataflow_api.h"
#include "mujoco_nativeccd_box_api.cpp"

void kernel_main() {
    constexpr auto a0=TensorAccessorArgs<0>();
    constexpr auto a1=TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2=TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    const auto inputs=TensorAccessor(a0,get_arg_val<uint32_t>(0));
    const auto metadata=TensorAccessor(a1,get_arg_val<uint32_t>(1));
    const auto outputs=TensorAccessor(a2,get_arg_val<uint32_t>(2));
    const uint32_t first=get_arg_val<uint32_t>(3),stride=get_arg_val<uint32_t>(4),count=get_arg_val<uint32_t>(5);
    static_assert(sizeof(native_ccd::Workspace)<=122880);
    cb_reserve_back(0,64);const uint32_t base=get_write_ptr(0);
    void* workspace=reinterpret_cast<void*>(base);
    auto* input=reinterpret_cast<double*>(base+122880);
    auto* packed=reinterpret_cast<uint32_t*>(base+131072);
    auto* output=reinterpret_cast<double*>(base+196608);
    // Workspace reuse is deliberate; the entry initializes every live field.
    for(uint32_t j=0;j<sizeof(native_ccd::Workspace)/4;j++)reinterpret_cast<volatile uint32_t*>(base)[j]=0xa5a5a5a5u;
    for(uint32_t index=first;index<count;index+=stride) {
        noc_async_read_page(index,inputs,base+122880);noc_async_read_barrier();
        uint32_t pair=reinterpret_cast<volatile uint32_t*>(base+122880)[64];
        for(uint32_t j=0;j<4;j++)noc_async_read_page(pair*4+j,metadata,base+131072+j*8192);
        noc_async_read_barrier();
        for(uint32_t j=0;j<32;j++)output[j]=0;
        int* descriptor=reinterpret_cast<int*>(packed+2);
        const float* vertices=reinterpret_cast<float*>(packed+16);
        const int* graphs=reinterpret_cast<int*>(packed+16+3*(descriptor[2]+descriptor[3]));
        int n=nativeccd_contacts(input,descriptor,vertices,graphs,output+1,output+14,workspace);
        output[0]=n;
        noc_async_write_page(index,outputs,base+196608);noc_async_write_barrier();
    }
}
