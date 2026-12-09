// Offline qualification only; never a native inference/training fallback.
#include "kernels/rvq/ordered_silu.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

uint32_t bits(float value) {uint32_t word;std::memcpy(&word,&value,4);return word;}

int main() {
    std::ifstream stream("silu_inputs.bin",std::ios::binary);
    uint32_t count=0;stream.read(reinterpret_cast<char*>(&count),4);if (!stream || !count) return 2;
    uint64_t values=0,failures=0;float max_error=0;
    for (uint32_t c=0;c<count;++c) {
        uint32_t size;stream.read(reinterpret_cast<char*>(&size),4);
        std::vector<float> input(size),expected(size);
        stream.read(reinterpret_cast<char*>(input.data()),size*4);stream.read(reinterpret_cast<char*>(expected.data()),size*4);
        if (!stream) return 3;
        for (uint32_t i=0;i<size;++i) {
            const float actual=rvq_silu(input[i]);const bool failed=bits(actual)!=bits(expected[i]);
            if (failed && failures<8) std::cerr<<"case="<<c<<" index="<<i<<" x="<<input[i]<<" actual="<<bits(actual)<<" expected="<<bits(expected[i])<<'\n';
            failures+=failed;max_error=std::fmax(max_error,std::fabs(actual-expected[i]));
        }
        values+=size;
    }
    std::cout<<"{\"cases\":"<<count<<",\"values\":"<<values<<",\"bitwise_failures\":"<<failures<<",\"maximum_absolute_error\":"<<max_error<<"}\n";
    return failures?1:0;
}
