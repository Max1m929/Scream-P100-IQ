#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
namespace kv192 {
struct Block { __half d; signed char q[32]; };
struct alignas(16) Row { Block b[8]; };
static_assert(sizeof(Block)==34 && sizeof(Row)==272);
__host__ __device__ inline bool valid(int pos,int ctx){
    return ctx>0 && ctx<=196608 && pos>=0 && pos<ctx;
}
__host__ __device__ inline signed char quant(float x,float d){
    if(d==0) return 0;
    int v=(int)roundf(x/d);
    return v < -127 ? -127 : v>127 ? 127 : v;
}
__host__ __device__ inline float get(const Row& r,int i){
    const Block& b=r.b[i>>5];
    return __half2float(b.d)*b.q[i&31];
}
// Each full warp writes a disjoint 34-byte block. Invalid state fails closed.
__device__ __forceinline__ void put(Row& row,float v){
    if(__any_sync(0xffffffff,!isfinite(v))){asm volatile("trap;");return;}
    float a=fabsf(v);
    for(int k=16;k;k>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,k));
    __half h=__double2half(double(a)/127.);
    float d=__half2float(h);
    if(!isfinite(d)){asm volatile("trap;");return;}
    Block& b=row.b[threadIdx.x>>5];
    int l=threadIdx.x&31;
    if(!l)b.d=h;
    b.q[l]=quant(v,d);
}
}
