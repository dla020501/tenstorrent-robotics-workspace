#include <cstdio>
#include <initializer_list>
#include <cstring>
#include <cmath>
#include <cstdint>
#include "mujoco_dd_split_bits_v2.hpp"
int main(){uint64_t state=0x876543210abcdef1ull;unsigned count=0;
 for(unsigned i=0;i<2000000;i++){
  state^=state<<13;state^=state>>7;state^=state<<17;uint64_t bits=state;
  if(i%2)bits=(bits&0x800fffffffffffffull)|(uint64_t(953+i%161)<<52);
  double v;memcpy(&v,&bits,8);volatile float h=float(v);volatile double residual=v-double(h);float l=float(residual);uint32_t eh,el,ah,al;float hh=h;memcpy(&eh,&hh,4);memcpy(&el,&l,4);mujoco_dd_split_bits::split(v,ah,al);
  if((!std::isnan(h)&&ah!=eh)||(!std::isnan(l)&&al!=el)){printf("FAIL %llx %x %x %x %x\n",(unsigned long long)bits,ah,eh,al,el);return 1;}count++;
 }
 // Exact ties and carries throughout the optimized exponent interval.
 for(int e=-70;e<=90;e++)for(unsigned m=0;m<8;m++)for(int delta=-1;delta<=1;delta++)for(unsigned sign=0;sign<2;sign++){
  uint64_t bits=(uint64_t(sign)<<63)|(uint64_t(e+1023)<<52)|((uint64_t(0xfffff8u+m)&0x7fffffu)<<29)|uint64_t(0x10000000+delta);double v;memcpy(&v,&bits,8);float h=float(v),l=float(v-double(h));uint32_t eh,el,ah,al;memcpy(&eh,&h,4);memcpy(&el,&l,4);mujoco_dd_split_bits::split(v,ah,al);if(ah!=eh||al!=el)return 2;count++;
 }
 for(uint64_t bits: {0ull,0x8000000000000000ull,1ull,0x8000000000000001ull,0x7fefffffffffffffull,0xffefffffffffffffull,0x7ff0000000000000ull,0xfff0000000000000ull,0x7ff8000000000000ull,0x7ff0000000000001ull}){
  double v;memcpy(&v,&bits,8);volatile float hh=float(v);float h=hh,l=float(v-double(h));uint32_t eh,el,ah,al;memcpy(&eh,&h,4);memcpy(&el,&l,4);mujoco_dd_split_bits::split(v,ah,al);if((!std::isnan(h)&&ah!=eh)||(!std::isnan(l)&&al!=el))return 3;count++;
 }
 printf("PASS %u bitwise splits\n",count);
}
