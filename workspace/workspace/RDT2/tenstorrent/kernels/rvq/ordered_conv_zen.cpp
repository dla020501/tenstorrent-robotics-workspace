#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

// Original CPU NN SGEMM: packed ZEN FMA blocks for the first 16 spatial
// rows (all 12 when rows=12), then add the prior C. The remaining eight
// rows of a 24-row convolution use the sequential nonfused PST path.
__attribute__((optimize("no-fast-math")))
void kernel_main() {
    constexpr uint32_t channels=get_compile_time_arg_val(0),outputs=get_compile_time_arg_val(1);
    constexpr uint32_t time=get_compile_time_arg_val(2),width=get_compile_time_arg_val(3);
    constexpr uint32_t stride=get_compile_time_arg_val(4),left=get_compile_time_arg_val(5);
    constexpr uint32_t rows=get_compile_time_arg_val(6),cores=get_compile_time_arg_val(7);
    constexpr uint32_t inner=channels*width,stored_channels=(channels+31)/32*32;
    constexpr uint32_t stored_inner=(inner+31)/32*32,chunk=inner==256?128:192;
    constexpr auto ai=TensorAccessorArgs<8>();
    constexpr auto aw=TensorAccessorArgs<decltype(ai)::next_compile_time_args_offset()>();
    constexpr auto ab=TensorAccessorArgs<decltype(aw)::next_compile_time_args_offset()>();
    constexpr auto ao=TensorAccessorArgs<decltype(ab)::next_compile_time_args_offset()>();
    TensorAccessor input(ai,get_common_arg_val<uint32_t>(0),stored_channels*4);
    TensorAccessor weight(aw,get_common_arg_val<uint32_t>(1),stored_inner*4);
    TensorAccessor bias(ab,get_common_arg_val<uint32_t>(2),outputs*4);
    TensorAccessor output(ao,get_common_arg_val<uint32_t>(3),outputs*4);
    CircularBuffer scratch(0);scratch.reserve_back(1);
    const uint32_t iptr=scratch.get_write_ptr(),wptr=iptr+time*stored_channels*4;
    const uint32_t bptr=wptr+stored_inner*4,optr=bptr+16*4;
    Noc noc(0);
    for (uint32_t row=0;row<time;++row)
        noc.async_read(input,CoreLocalMem<uint32_t>(iptr+row*stored_channels*4),stored_channels*4,{.page_id=row},{});
    noc.async_read_barrier();
    auto values=reinterpret_cast<volatile float*>(iptr);
    auto weights=reinterpret_cast<volatile float*>(wptr);
    auto biases=reinterpret_cast<volatile float*>(bptr);
    auto result=reinterpret_cast<volatile float*>(optr);
    for (uint32_t block=get_arg_val<uint32_t>(0);block<outputs/16;block+=cores) {
        noc.async_read(bias,CoreLocalMem<uint32_t>(bptr),64,{.page_id=0,.offset_bytes=block*64},{});
        noc.async_read_barrier();
        for (uint32_t out=0;out<16;++out) {
            for (uint32_t offset=0;offset<stored_inner*4;offset+=4096) {
                const uint32_t bytes=stored_inner*4-offset<4096?stored_inner*4-offset:4096;
                noc.async_read(weight,CoreLocalMem<uint32_t>(wptr+offset),bytes,
                    {.page_id=block*16+out,.offset_bytes=offset},{});
            }
            noc.async_read_barrier();
            for (uint32_t row=0;row<rows;++row) {
                volatile float sum=biases[out];
                for (uint32_t start=0;start<inner;start+=chunk) {
                    volatile float partial=0.0f;
                    const uint32_t end=start+chunk<inner?start+chunk:inner;
                    for (uint32_t index=start;index<end;++index) {
                        const uint32_t channel=index/width,kernel=index%width;
                        const int source=int(row*stride+kernel)-int(left);
                        const float x=source>=0 && source<int(time)?values[source*stored_channels+channel]:0.0f;
                        const float w=weights[index];
                        if (row<16) partial=__builtin_fmaf(x,w,partial);
                        else {volatile float product=x*w;sum=sum+product;}
                    }
                    if (row<16) sum=sum+partial;
                }
                result[row*16+out]=sum;
            }
        }
        for (uint32_t row=0;row<rows;++row)
            noc.async_write(CoreLocalMem<uint32_t>(optr+row*64),output,64,{},
                {.page_id=row,.offset_bytes=block*64});
        noc.async_write_barrier();
    }
}
