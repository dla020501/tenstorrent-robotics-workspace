#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

// Split BF16 into two exactly representable four-significant-bit values.
// This works directly on the BF16 words, including subnormals and signed
// zeros. No FPU reduction, host values or floating-point conversions enter.
void kernel_main() {
    constexpr uint32_t tiles=get_compile_time_arg_val(0),cores=get_compile_time_arg_val(1);
    constexpr auto ai=TensorAccessorArgs<2>();
    constexpr auto ah=TensorAccessorArgs<decltype(ai)::next_compile_time_args_offset()>();
    constexpr auto al=TensorAccessorArgs<decltype(ah)::next_compile_time_args_offset()>();
    TensorAccessor input(ai,get_common_arg_val<uint32_t>(0),2048);
    TensorAccessor high(ah,get_common_arg_val<uint32_t>(1),2048);
    TensorAccessor low(al,get_common_arg_val<uint32_t>(2),2048);
    CircularBuffer scratch(0);scratch.reserve_back(1);
    const uint32_t iptr=scratch.get_write_ptr(),hptr=iptr+2048,lptr=hptr+2048;
    auto values=reinterpret_cast<volatile uint16_t*>(iptr);
    auto coarse=reinterpret_cast<volatile uint16_t*>(hptr);
    auto residual=reinterpret_cast<volatile uint16_t*>(lptr);
    Noc noc(0);
    for (uint32_t tile=get_arg_val<uint32_t>(0);tile<tiles;tile+=cores) {
        noc.async_read(input,CoreLocalMem<uint32_t>(iptr),2048,{.page_id=tile},{});
        noc.async_read_barrier();
        for (uint32_t index=0;index<1024;++index) {
            const uint32_t word=values[index],sign=word&0x8000,exponent=(word>>7)&255,tail=word&15;
            coarse[index]=exponent==255?word:word&0xFFF0;
            uint32_t remaining=sign;
            if (exponent!=255 && tail) {
                if (exponent==0) remaining|=tail;
                else {
                    const uint32_t highest=tail>=8?3:tail>=4?2:tail>=2?1:0;
                    const int shifted=int(exponent)-7+int(highest);
                    if (shifted>0) remaining|=(uint32_t(shifted)<<7)|((tail<<(7-highest))&127);
                    else remaining|=tail<<(exponent-1);
                }
            }
            residual[index]=remaining;
        }
        noc.async_write(CoreLocalMem<uint32_t>(hptr),high,2048,{}, {.page_id=tile});
        noc.async_write(CoreLocalMem<uint32_t>(lptr),low,2048,{}, {.page_id=tile});
        noc.async_write_barrier();
    }
}
