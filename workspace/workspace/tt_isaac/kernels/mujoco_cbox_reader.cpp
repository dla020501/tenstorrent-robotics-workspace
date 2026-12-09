#include "api/dataflow/dataflow_api.h"
#include "mujoco_cbox_workspace_api.cpp"

void kernel_main() {
    const auto input=TensorAccessor(TensorAccessorArgs<0>(),get_arg_val<uint32_t>(0));
    constexpr auto output_args=TensorAccessorArgs<TensorAccessorArgs<0>::next_compile_time_args_offset()>();
    const auto output=TensorAccessor(output_args,get_arg_val<uint32_t>(1));
    const uint32_t first=get_arg_val<uint32_t>(2),stride=get_arg_val<uint32_t>(3),count=get_arg_val<uint32_t>(4);
    static_assert(sizeof(mujoco_cbox::Workspace)<=15872);
    cb_reserve_back(0,8);const uint32_t base=get_write_ptr(0);
    auto* workspace=reinterpret_cast<mujoco_cbox::Workspace*>(base+512);
    auto* packed=reinterpret_cast<volatile uint32_t*>(base+16384);
    for(uint32_t index=first;index<count;index+=stride) {
        noc_async_read_page(index,input,base);noc_async_read_barrier();
        for(uint32_t j=0;j<2048;j++)packed[j]=0;
        int n=cbox_contacts_workspace(reinterpret_cast<const double*>(base),reinterpret_cast<double*>(base+16384+8),workspace);
        packed[0]=static_cast<uint32_t>(n);packed[1]=sizeof(mujoco_cbox::Workspace);
        noc_async_write_page(index,output,base+16384);noc_async_write_barrier();
    }
}
