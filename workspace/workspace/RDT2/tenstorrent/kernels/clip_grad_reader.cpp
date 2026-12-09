#include <cstdint>
#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t phase=get_compile_time_arg_val(2);
    constexpr bool partition=get_compile_time_arg_val(3);
    constexpr auto accessor=TensorAccessorArgs<4>();
    CircularBuffer input(0),mask(1),coefficient(4);
    Noc noc(0);
    if constexpr (phase==1) {
        TensorAccessor partial(accessor,get_common_arg_val<uint32_t>(0),4096);
        for (uint32_t i=0;i<get_compile_time_arg_val(0);++i) {
            input.reserve_back(1);
            noc.async_read(partial,CoreLocalMem<uint32_t>(input.get_write_ptr()),4096,{.page_id=i},{});
            noc.async_read_barrier();input.push_back(1);
        }
    } else {
        if constexpr (phase==2) {
            TensorAccessor coef(accessor,get_common_arg_val<uint32_t>(2),4096);
            coefficient.reserve_back(1);
            noc.async_read(coef,CoreLocalMem<uint32_t>(coefficient.get_write_ptr()),4096,{.page_id=0},{});
            noc.async_read_barrier();coefficient.push_back(1);
        }
        const uint32_t count=get_arg_val<uint32_t>(0);
        for (uint32_t p=0;p<count;++p) {
            const uint32_t offset=1+(partition?6:4)*p;
            const uint32_t rows=get_arg_val<uint32_t>(offset+1),cols=get_arg_val<uint32_t>(offset+2);
            const uint32_t tiles=((rows+31)/32)*((cols+31)/32);
            TensorAccessor gradient(accessor,get_arg_val<uint32_t>(offset),4096);
            mask.reserve_back(4);
            auto* data=reinterpret_cast<volatile uint16_t*>(mask.get_write_ptr());
            for (uint32_t variant=0;variant<4;++variant) {
                const uint32_t valid_rows=(variant&1) && rows%32?rows%32:32;
                const uint32_t valid_cols=(variant&2) && cols%32?cols%32:32;
                for (uint32_t r=0;r<32;++r) {
                    for (uint32_t c=0;c<32;++c) {
                        const uint32_t index=(r/16)*512+(c/16)*256+(r%16)*16+c%16;
                        data[variant*1024+index]=(r<valid_rows && c<valid_cols)?0x3f80:0;
                    }
                }
            }
            mask.push_back(4);
            const uint32_t first=partition?get_arg_val<uint32_t>(offset+4):0;
            const uint32_t count=partition?get_arg_val<uint32_t>(offset+5):tiles;
            for (uint32_t tile=first;tile<first+count;++tile) {
                input.reserve_back(1);
                noc.async_read(gradient,CoreLocalMem<uint32_t>(input.get_write_ptr()),4096,{.page_id=tile},{});
                noc.async_read_barrier();input.push_back(1);
            }
        }
    }
}
