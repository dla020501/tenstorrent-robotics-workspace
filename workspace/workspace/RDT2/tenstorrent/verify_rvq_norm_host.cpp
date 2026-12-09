// CPU-only diagnostic: compare the installed AVX512 Welford header against
// original GroupNorm statistics. This executable is never a native fallback.
#include <ATen/native/cpu/moments_utils.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include "kernels/rvq/ordered_moments.hpp"

uint32_t bits(float value) {uint32_t word;std::memcpy(&word,&value,4);return word;}

int main() {
    std::ifstream stream("norm_inputs.bin",std::ios::binary);
    uint32_t count=0;stream.read(reinterpret_cast<char*>(&count),4);
    if (!stream || !count) return 2;
    uint32_t mean_failures=0,rstd_failures=0,fused_affine_failures=0,separate_affine_failures=0;
    uint64_t outputs=0;
    uint32_t portable_mean_failures=0,portable_variance_failures=0;
    for (uint32_t case_id=0;case_id<count;++case_id) {
        uint32_t channels,time;stream.read(reinterpret_cast<char*>(&channels),4);stream.read(reinterpret_cast<char*>(&time),4);
        const uint32_t size=channels*time;
        std::vector<float> x(size),weight(channels),bias(channels),expected_mean(1),expected_rstd(1),expected(size);
        for (auto* value:{&x,&weight,&bias,&expected_mean,&expected_rstd,&expected})
            stream.read(reinterpret_cast<char*>(value->data()),value->size()*4);
        if (!stream) return 3;
        auto [mean,variance]=at::native::RowwiseMoments(x.data(),size);
        std::vector<float> ntc(size);
        for (uint32_t c=0;c<channels;++c) for (uint32_t t=0;t<time;++t) ntc[t*channels+c]=x[c*time+t];
        float portable_mean,portable_variance;
        rvq_moments8(ntc.data(),channels,time,portable_mean,portable_variance);
        portable_mean_failures+=bits(portable_mean)!=bits(mean);
        portable_variance_failures+=bits(portable_variance)!=bits(variance);
        const float rstd=1.0/std::sqrt(std::max(variance,0.0f)+1.0e-6);
        mean_failures+=bits(mean)!=bits(expected_mean[0]);rstd_failures+=bits(rstd)!=bits(expected_rstd[0]);
        for (uint32_t c=0;c<channels;++c) {
            const float scale=rstd*weight[c];
            const float offset=std::fma(-scale,mean,bias[c]);
            volatile float product=-scale*mean;
            const float separate_offset=product+bias[c];
            for (uint32_t t=0;t<time;++t) {
                const uint32_t i=c*time+t;
                const float fused=std::fma(scale,x[i],offset);
                volatile float multiplied=scale*x[i];
                const float separate=multiplied+separate_offset;
                fused_affine_failures+=bits(fused)!=bits(expected[i]);
                separate_affine_failures+=bits(separate)!=bits(expected[i]);
            }
        }
        outputs+=size;
    }
    std::cout<<"{\"vector_width\":"<<at::vec::Vectorized<float>::size()<<",\"cases\":"<<count<<",\"outputs\":"<<outputs<<",\"mean_failures\":"<<mean_failures
        <<",\"rstd_failures\":"<<rstd_failures<<",\"fused_affine_failures\":"<<fused_affine_failures
        <<",\"separate_affine_failures\":"<<separate_affine_failures
        <<",\"portable_mean_failures\":"<<portable_mean_failures<<",\"portable_variance_failures\":"<<portable_variance_failures<<"}\n";
    return mean_failures || rstd_failures || portable_mean_failures || portable_variance_failures;
}
