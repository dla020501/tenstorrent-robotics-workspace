#pragma once
#include <cstdint>
#include "api/compile_time_args.h"

struct ResidentPhase {
    uint32_t op,a,b,out,m,n,k,ta,tb,heads,ga,gb,cast,af,bf,seed,second,ao,bo,oo;
};

inline ResidentPhase resident_phase(const volatile uint32_t* words) {
    return {words[0],words[1],words[2],words[3],words[4],words[5],words[6],
            words[7],words[8],words[9],words[10],words[11],words[12],
            words[13],words[14],words[15],words[16],words[17],words[18],words[19]};
}
