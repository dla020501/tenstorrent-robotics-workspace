#pragma once
#include <stdint.h>

// All operations below execute on the NPU dataflow RISC-V. Volatile
// intermediates preserve the original FP32 multiply/add boundaries.
inline float rvq_sum_squared_32(const volatile float* values) {
    volatile float partial[8]={0,0,0,0,0,0,0,0};
    for (uint32_t k=0;k<32;++k) {
        volatile float product=values[k]*values[k];
        partial[k%8]=partial[k%8]+product;
    }
    volatile float sum=partial[0];
    for (uint32_t k=1;k<8;++k) sum=sum+partial[k];
    return sum;
}

inline float rvq_dot_32(const volatile float* first,const volatile float* second) {
    volatile float partial[4]={0,0,0,0};
    for (uint32_t k=0;k<32;++k) {
        volatile float product=first[k]*second[k];
        partial[k%4]=partial[k%4]+product;
    }
    volatile float even=partial[0]+partial[2];
    volatile float odd=partial[1]+partial[3];
    return even+odd;
}

inline float rvq_sqrt_rne(float value) {
    union {float value;uint32_t bits;} input{value},output{};
    uint32_t mantissa=input.bits&0x7FFFFFU;
    int exponent=int((input.bits>>23)&255);
    if (exponent==255 || (exponent==0 && mantissa==0)) return value;
    if (exponent==0) {
        exponent=-126;
        while (mantissa<(1U<<23)) {mantissa<<=1;--exponent;}
    } else {mantissa|=1U<<23;exponent-=127;}
    if (exponent&1) {mantissa<<=1;--exponent;}
    uint64_t remainder=uint64_t(mantissa)<<23;
    uint64_t root=0,bit=uint64_t(1)<<46;
    while (bit) {
        if (remainder>=root+bit) {remainder-=root+bit;root=(root>>1)+bit;}
        else root>>=1;
        bit>>=2;
    }
    // For integer N, sqrt(N) > floor(sqrt(N)) + 1/2 iff remainder > root.
    if (remainder>root) ++root;
    exponent=exponent/2+127;
    if (root==(1U<<24)) {root>>=1;++exponent;}
    output.bits=(uint32_t(exponent)<<23)|(uint32_t(root)&0x7FFFFFU);
    return output.value;
}

// Device kernels enable fast-math globally. A real division is required:
// hoisting 1/denominator and multiplying adds another FP32 rounding.
__attribute__((noinline,optimize("no-fast-math")))
static float rvq_div_rne(float numerator,float denominator) {
    return numerator/denominator;
}

inline void rvq_normalize_32(volatile float* values) {
    float denominator=rvq_sqrt_rne(rvq_sum_squared_32(values));
    if (denominator<1.0e-12f) denominator=1.0e-12f;
    for (uint32_t k=0;k<32;++k) values[k]=rvq_div_rne(values[k],denominator);
}
