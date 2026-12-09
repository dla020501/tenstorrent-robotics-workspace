#pragma once
#include <stdint.h>
namespace mujoco_dd_split_bits {
inline void split(double value,uint32_t& high,uint32_t& low){
 union D{double f;uint64_t u;} d;d.f=value;uint32_t upper=uint32_t(d.u>>32),lower=uint32_t(d.u),sign=upper&0x80000000u;int exponent=int((upper>>20)&2047)-1023;
 if(((upper&0x7fffffffu)|lower)==0){high=sign;low=0;return;}
 if(exponent>=-70&&exponent<=90){
  uint32_t mantissa=0x800000u|((upper&0xfffffu)<<3)|(lower>>29),tail=lower&0x1fffffffu;
  bool up=tail>0x10000000u||(tail==0x10000000u&&(mantissa&1));uint32_t rounded=mantissa+unsigned(up);
  high=sign|(uint32_t(exponent+127+(rounded>>24))<<23)|(rounded&0x7fffffu);
  int32_t residual=int32_t(tail)-(up?0x20000000:0);
  if(!residual){low=0;return;}
  uint32_t magnitude=residual<0?uint32_t(-residual):uint32_t(residual);unsigned bit=31-__builtin_clz(magnitude);int shift=int(bit)-23;uint32_t m;
  if(shift>0){m=magnitude>>shift;uint32_t rem=magnitude&((1u<<shift)-1),half=1u<<(shift-1);m+=rem>half||(rem==half&&(m&1));}
  else m=magnitude<<(-shift);
  low=(sign^(residual<0?0x80000000u:0))|(uint32_t(exponent-52+int(bit)+127+(m>>24))<<23)|(m&0x7fffffu);return;
 }
 union F{float f;uint32_t u;} h,l;h.f=float(value);l.f=float(value-double(h.f));high=h.u;low=l.u;
}
}
