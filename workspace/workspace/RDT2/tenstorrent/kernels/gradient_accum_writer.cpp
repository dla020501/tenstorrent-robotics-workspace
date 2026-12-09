#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cores=get_compile_time_arg_val(0);
    constexpr auto acc=TensorAccessorArgs<1>();
    const uint32_t core=get_arg_val<uint32_t>(0),count=get_common_arg_val<uint32_t>(1);
    TensorAccessor commands(acc,get_common_arg_val<uint32_t>(0),128);
    CircularBuffer scratch(6),output(3);Noc noc(1);
    for (uint32_t p=0;p<count;++p) {
        const uint32_t ptr=scratch.get_write_ptr();
        noc.async_read(commands,CoreLocalMem<uint32_t>(ptr),128,{.page_id=p},{});noc.async_read_barrier();
        const volatile uint32_t* d=reinterpret_cast<volatile uint32_t*>(ptr);
        const uint32_t address=d[1],tiles=d[2];TensorAccessor target(acc,address,4096);
        for (uint32_t tile=core;tile<tiles;tile+=cores) {
            output.wait_front(1);
            noc.async_write(CoreLocalMem<uint32_t>(output.get_read_ptr()),target,4096,{}, {.page_id=tile});
            noc.async_write_barrier();output.pop_front(1);
        }
    }
}
