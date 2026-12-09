#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

// Six-row NN SGEMM in the installed CPU MKL PST path. In the two-value
// alignment prefix of odd output columns, each eight-product update is
// (((sum+p0)+p1)+p2)+p3 + (((p4+p5)+p6)+p7). Other rows add sequentially.
// No host arithmetic or original-reference intermediates enter this kernel.
__attribute__((optimize("no-fast-math")))
void kernel_main() {
    constexpr uint32_t channels=get_compile_time_arg_val(0),outputs=get_compile_time_arg_val(1);
    constexpr uint32_t time=get_compile_time_arg_val(2),width=get_compile_time_arg_val(3);
    constexpr uint32_t stride=get_compile_time_arg_val(4),left=get_compile_time_arg_val(5);
    constexpr uint32_t cores=get_compile_time_arg_val(6),rows=6,inner=channels*width;
    constexpr auto ai=TensorAccessorArgs<7>();
    constexpr auto aw=TensorAccessorArgs<decltype(ai)::next_compile_time_args_offset()>();
    constexpr auto ab=TensorAccessorArgs<decltype(aw)::next_compile_time_args_offset()>();
    constexpr auto ao=TensorAccessorArgs<decltype(ab)::next_compile_time_args_offset()>();
    TensorAccessor input(ai,get_common_arg_val<uint32_t>(0),channels*4);
    TensorAccessor weight(aw,get_common_arg_val<uint32_t>(1),inner*4);
    TensorAccessor bias(ab,get_common_arg_val<uint32_t>(2),outputs*4);
    TensorAccessor output(ao,get_common_arg_val<uint32_t>(3),outputs*4);
    CircularBuffer scratch(0);scratch.reserve_back(1);
    const uint32_t iptr=scratch.get_write_ptr(),wptr=iptr+time*channels*4;
    const uint32_t bptr=wptr+inner*4,optr=bptr+16*4;
    Noc noc(0);
    for (uint32_t row=0;row<time;++row)
        noc.async_read(input,CoreLocalMem<uint32_t>(iptr+row*channels*4),channels*4,{.page_id=row},{});
    noc.async_read_barrier();
    auto values=reinterpret_cast<volatile float*>(iptr);
    auto weights=reinterpret_cast<volatile float*>(wptr);
    auto biases=reinterpret_cast<volatile float*>(bptr);
    auto result=reinterpret_cast<volatile float*>(optr);
    for (uint32_t block=get_arg_val<uint32_t>(0);block<outputs/16;block+=cores) {
        noc.async_read(bias,CoreLocalMem<uint32_t>(bptr),64,{.page_id=0,.offset_bytes=block*64},{});
        noc.async_read_barrier();
        for (uint32_t out=0;out<16;++out) {
            for (uint32_t offset=0;offset<inner*4;offset+=channels*4)
                noc.async_read(weight,CoreLocalMem<uint32_t>(wptr+offset),channels*4,
                    {.page_id=block*16+out,.offset_bytes=offset},{});
            noc.async_read_barrier();
            volatile float sums[rows];
            for (uint32_t row=0;row<rows;++row) sums[row]=biases[out];
            for (uint32_t index=0;index<inner;index+=8) {
                for (uint32_t row=0;row<rows;++row) {
                    volatile float products[8];
                    for (uint32_t offset=0;offset<8;++offset) {
                        const uint32_t channel=(index+offset)/width,kernel=(index+offset)%width;
                        const int source=int(row*stride+kernel)-int(left);
                        const float x=source>=0 && source<int(time)?values[source*channels+channel]:0.0f;
                        products[offset]=x*weights[index+offset];
                    }
                    volatile float first=sums[row];
                    for (uint32_t offset=0;offset<4;++offset) first=first+products[offset];
                    if ((out&1) && row<2) {
                        volatile float second=products[4]+products[5];
                        second=second+products[6];second=second+products[7];
                        sums[row]=first+second;
                    } else {
                        for (uint32_t offset=4;offset<8;++offset) first=first+products[offset];
                        sums[row]=first;
                    }
                }
            }
            for (uint32_t row=0;row<rows;++row) result[row*16+out]=sums[row];
        }
        for (uint32_t row=0;row<rows;++row)
            noc.async_write(CoreLocalMem<uint32_t>(optr+row*64),output,64,{},
                {.page_id=row,.offset_bytes=block*64});
        noc.async_write_barrier();
    }
}
