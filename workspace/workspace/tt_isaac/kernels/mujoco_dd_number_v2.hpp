#pragma once
#include <cmath>
// Portable two-FP32 arithmetic prototype. No claim of device acceleration.
namespace mujoco_dd {
struct Number {
 float hi,lo;
 Number():hi(0.f),lo(0.f){}
 Number(float x):hi(x),lo(0.f){}
 Number(double x):hi(float(x)),lo(std::isfinite(x)?float(x-double(hi)):0.f){}
 Number(int x):Number(double(x)){}
 Number(unsigned x):Number(double(x)){}
 Number(float h,float l):hi(h),lo(l){}
 explicit operator double()const{return double(hi)+double(lo);}
 explicit operator unsigned()const{return unsigned(double(*this));}
};
inline Number renorm(float a,float b){const float s=a+b;return Number(s,b-(s-a));}
inline Number operator+(Number a,Number b){const float s=a.hi+b.hi,v=s-a.hi,e=(a.hi-(s-v))+(b.hi-v);return renorm(s,e+(a.lo+b.lo));}
inline Number operator-(Number a){return Number(-a.hi,-a.lo);}
inline Number operator-(Number a,Number b){return a+(-b);}
inline Number operator*(Number a,Number b){
 const float p=a.hi*b.hi;
 const float ac=4097.f*a.hi,ah=ac-(ac-a.hi),al=a.hi-ah;
 const float bc=4097.f*b.hi,bh=bc-(bc-b.hi),bl=b.hi-bh;
 const float e=((ah*bh-p)+ah*bl+al*bh)+al*bl;
 return renorm(p,((e+a.hi*b.lo)+a.lo*b.hi)+a.lo*b.lo);
}
inline Number operator/(Number a,Number b){
 const float q=a.hi/b.hi;
 if(!std::isfinite(q))return Number(q);
 const Number residual=a-b*Number(q);
 return renorm(q,(residual.hi+residual.lo)/b.hi);
}
inline Number& operator+=(Number& a,Number b){return a=a+b;}
inline Number& operator-=(Number& a,Number b){return a=a-b;}
inline Number& operator*=(Number& a,Number b){return a=a*b;}
inline Number& operator/=(Number& a,Number b){return a=a/b;}
inline bool operator<(Number a,Number b){return a.hi<b.hi||(a.hi==b.hi&&a.lo<b.lo);}
inline bool operator>(Number a,Number b){return b<a;}
inline bool operator<=(Number a,Number b){return a.hi<b.hi||(a.hi==b.hi&&a.lo<=b.lo);}
inline bool operator>=(Number a,Number b){return b<=a;}
inline bool operator==(Number a,Number b){return a.hi==b.hi&&a.lo==b.lo;}
inline bool operator!=(Number a,Number b){return !(a==b);}
inline bool isfinite(Number a){return std::isfinite(a.hi)&&std::isfinite(a.lo);}
inline Number sqrt(Number a){
 const float x=std::sqrt(a.hi);
 if(x==0.f||!std::isfinite(x))return Number(x);
 return Number(x)+(a-Number(x)*Number(x))/Number(2.f*x);
}
}
