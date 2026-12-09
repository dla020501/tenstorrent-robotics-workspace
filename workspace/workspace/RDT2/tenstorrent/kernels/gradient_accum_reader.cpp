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
    const uint32_t core=get_arg_val<uint32_t>(0),count=get_common_arg_val<uint32_t>(1),mode=get_common_arg_val<uint32_t>(2);
    TensorAccessor commands(acc,get_common_arg_val<uint32_t>(0),128);
    CircularBuffer metadata(5),old(2);
    Noc noc(0);
    for (uint32_t p=0;p<count;++p) {
        metadata.reserve_back(1);
        const uint32_t ptr=metadata.get_write_ptr();
        noc.async_read(commands,CoreLocalMem<uint32_t>(ptr),128,{.page_id=p},{});noc.async_read_barrier();
        const volatile uint32_t* d=reinterpret_cast<volatile uint32_t*>(ptr);
        const uint32_t source=d[0],target=d[1],tiles=d[2],bf16=d[3],bytes=bf16?2048:4096;
        metadata.push_back(1);
        TensorAccessor gradient(acc,source,bytes),sum(acc,target,4096);
        CircularBuffer input(bf16?0:1);
        for (uint32_t tile=core;tile<tiles;tile+=cores) {
            input.reserve_back(1);
            noc.async_read(gradient,CoreLocalMem<uint32_t>(input.get_write_ptr()),bytes,{.page_id=tile},{});
            if (mode==1) {
                old.reserve_back(1);
                noc.async_read(sum,CoreLocalMem<uint32_t>(old.get_write_ptr()),4096,{.page_id=tile},{});
            }
            noc.async_read_barrier();input.push_back(1);
            if (mode==1) old.push_back(1);
        }
    }
}
