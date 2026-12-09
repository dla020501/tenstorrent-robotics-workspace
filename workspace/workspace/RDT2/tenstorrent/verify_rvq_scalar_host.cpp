// Offline host qualification of the exact FP32 helpers before NPU execution.
#include "kernels/rvq/scalar_fp32.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <xmmintrin.h>

uint32_t bits(float value) {uint32_t output;std::memcpy(&output,&value,4);return output;}

int main() {
    // GCC fast-math startup enables FTZ/DAZ on this x86 host. Keep the
    // reference sqrt IEEE so subnormal inputs are tested, as on RISC-V.
    _mm_setcsr(_mm_getcsr()&~0x8040U);
    uint32_t rng=20261105,sqrt_failures=0,sqrt_checked=0;
    for (uint32_t i=0;i<1000000;++i) {
        rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
        uint32_t word=rng&0x7FFFFFFFU;
        if (word>=0x7F800000U) continue;
        ++sqrt_checked;
        float value;std::memcpy(&value,&word,4);
        sqrt_failures+=bits(rvq_sqrt_rne(value))!=bits(std::sqrt(value));
    }
    std::ifstream stream("scalar_inputs.bin",std::ios::binary);
    uint32_t cases=0;stream.read(reinterpret_cast<char*>(&cases),4);
    if (!stream || !cases) return 2;
    uint32_t normalization_failures=0,dot_failures=0,distance_failures=0;
    for (uint32_t c=0;c<cases;++c) {
        std::vector<float> query(96),books(32768),expected_query(96),expected_books(32768),product(3072),distance(3072);
        for (auto* value:{&query,&books,&expected_query,&expected_books,&product,&distance})
            stream.read(reinterpret_cast<char*>(value->data()),value->size()*4);
        if (!stream) return 3;
        for (uint32_t row=0;row<3;++row) rvq_normalize_32(query.data()+row*32);
        for (uint32_t row=0;row<1024;++row) rvq_normalize_32(books.data()+row*32);
        for (uint32_t i=0;i<96;++i) normalization_failures+=bits(query[i])!=bits(expected_query[i]);
        for (uint32_t i=0;i<32768;++i) normalization_failures+=bits(books[i])!=bits(expected_books[i]);
        for (uint32_t row=0;row<3;++row) {
            const float q2=rvq_sum_squared_32(query.data()+row*32);
            for (uint32_t code=0;code<1024;++code) {
                const float w2=rvq_sum_squared_32(books.data()+code*32);
                const float actual=rvq_dot_32(query.data()+row*32,books.data()+code*32);
                volatile float doubled=2.0f*actual;
                volatile float first=q2-doubled;
                const float result=first+w2;
                dot_failures+=bits(actual)!=bits(product[row*1024+code]);
                distance_failures+=bits(result)!=bits(distance[row*1024+code]);
            }
        }
    }
    std::cout<<"{\"cases\":"<<cases<<",\"sqrt_checked\":"<<sqrt_checked<<",\"sqrt_failures\":"<<sqrt_failures
        <<",\"normalization_failures\":"<<normalization_failures<<",\"dot_failures\":"<<dot_failures
        <<",\"distance_failures\":"<<distance_failures<<"}\n";
    return sqrt_failures || normalization_failures || dot_failures || distance_failures;
}
