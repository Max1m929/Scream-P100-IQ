#pragma once
// The GDP K projection already comes in Q4_K. Recreate the reference
// BF16 rounding at use time, retaining the FP16 KV cache and FP32 dots.
__device__ __forceinline__ float long_k_weight(const uint8_t* b,int i){
    const int g=i>>5;
    const auto* s=b+4;
    const int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
    const int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
    const int q=(b[16+32*(g>>1)+(i&31)]>>(4*(g&1)))&15;
    const auto* h=reinterpret_cast<const __half*>(b);
    const float v=__fsub_rn(__half2float(h[0])*float(scale*q),__half2float(h[1])*float(mn));
    const unsigned u=__float_as_uint(v);
    return __uint_as_float((u+0x7fff+((u>>16)&1))&0xffff0000u);
}
__global__ void long_k_expand(const uint8_t* w,float* out){
    out[blockIdx.x*256+threadIdx.x]=long_k_weight(w+blockIdx.x*144,threadIdx.x);
}
#ifndef IQ_Q4_FAST
__global__ void long_k_mv(const uint8_t* w,const float* x,float* y){
    const int row=blockIdx.x*8+(threadIdx.x>>5),lane=threadIdx.x&31;
    const auto* base=w+size_t(row)*(N/256)*144;
    float sum=0;
#pragma unroll 2
    for(int b=0;b<N/256;b++){
        const int offset=b*256+8*lane;
        const float4 v=__ldg(reinterpret_cast<const float4*>(x+offset));
        const float4 z=__ldg(reinterpret_cast<const float4*>(x+offset+4));
        const float a[]={v.x,v.y,v.z,v.w,z.x,z.y,z.z,z.w};
#pragma unroll
        for(int j=0;j<8;j++) sum=fmaf(long_k_weight(base+b*144,8*lane+j),a[j],sum);
    }
    sum=warp_sum(sum);
    if(!lane)y[row]=sum;
}

// RC2: share packed K across positions, reuse each activation across two rows.
// Same lane order as long_k_mv. No implicit BF16 conversion of the KV cache.
template<int T>
__global__ void long_k_verify(const uint8_t* w,const float* x,int ldx,float* y,int ldy){
    const int row=blockIdx.x*16+(threadIdx.x>>5)*2,lane=threadIdx.x&31;
    float sum[2][T]={};
#pragma unroll 1
    for(int b=0;b<N/256;b++){
#pragma unroll
        for(int j=0;j<8;j++){
            float xx[T];
#pragma unroll
            for(int t=0;t<T;t++) xx[t]=__ldg(x+t*ldx+256*b+8*lane+j);
#pragma unroll
            for(int r=0;r<2;r++){
                float value=long_k_weight(w+(size_t(row+r)*(N/256)+b)*144,8*lane+j);
#pragma unroll
                for(int t=0;t<T;t++)sum[r][t]=fmaf(value,xx[t],sum[r][t]);
            }
        }
    }
#pragma unroll
    for(int r=0;r<2;r++){
#pragma unroll
        for(int t=0;t<T;t++){
            float v=warp_sum(sum[r][t]);
            if(!lane)y[t*ldy+row+r]=v;
        }
    }
}

#else
// IQ_Q4_FAST (opt-in): decode each 256-value block once per lane instead of
// once per value. A lane owns columns 8*lane..8*lane+7: they share scale
// group g=lane>>2, d, dmin, scale and min, and their quants are the eight
// consecutive qs bytes at b+16+32*(g>>1)+8*(lane&3). A half has <=11
// significand bits and scale*q <= 63*15 < 2^10, so d*(scale*q) and
// dmin*min are exact in f32 in either multiplication order (no rounding);
// only __fsub_rn and the BF16 rounding round, with the reference bits.
// The fmaf sequence (b ascending, j ascending, same warp_sum) is unchanged.
struct LongKBlock {
    float dscale,dm;
    unsigned q0,q1;
    __device__ __forceinline__ float weight(int j) const {
        const unsigned q=(j<4?q0>>(8*j):q1>>(8*(j-4)))&15u;
        const float v=__fsub_rn(dscale*__uint2float_rn(q),dm);
        const unsigned u=__float_as_uint(v);
        return __uint_as_float((u+0x7fff+((u>>16)&1))&0xffff0000u);
    }
};
__device__ __forceinline__ LongKBlock long_k_block(const uint8_t* b,int g,int qoff,int nsh){
    const auto* s=b+4;
    const int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
    const int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
    const unsigned dh=__ldg(reinterpret_cast<const unsigned*>(b));
    const float d=__half2float(__ushort_as_half(dh&0xffffu));
    const float m=__half2float(__ushort_as_half(dh>>16));
    const uint2 qw=__ldg(reinterpret_cast<const uint2*>(b+qoff));
    return {d*float(scale),m*float(mn),qw.x>>nsh,qw.y>>nsh};
}
__device__ __forceinline__ float long_k_f4(const float4& v,int j){
    return j==0?v.x:j==1?v.y:j==2?v.z:v.w;
}
__global__ void long_k_mv(const uint8_t* w,const float* x,float* y){
    const int row=blockIdx.x*8+(threadIdx.x>>5),lane=threadIdx.x&31;
    const int g=lane>>2,qoff=16+32*(g>>1)+8*(lane&3),nsh=(g&1)*4;
    const auto* base=w+size_t(row)*(N/256)*144;
    float sum=0;
#pragma unroll 2
    for(int b=0;b<N/256;b++){
        const int offset=b*256+8*lane;
        const float4 v=__ldg(reinterpret_cast<const float4*>(x+offset));
        const float4 z=__ldg(reinterpret_cast<const float4*>(x+offset+4));
        const float a[]={v.x,v.y,v.z,v.w,z.x,z.y,z.z,z.w};
        const LongKBlock k=long_k_block(base+b*144,g,qoff,nsh);
#pragma unroll
        for(int j=0;j<8;j++) sum=fmaf(k.weight(j),a[j],sum);
    }
    sum=warp_sum(sum);
    if(!lane)y[row]=sum;
}

// RC2: share packed K across positions, reuse each activation across two rows.
// Same lane order and fmaf order as long_k_mv. ldx is N in the mvT call sites,
// so each lane's eight x values (two float4 at +8*lane) are 16-byte aligned.
template<int T>
__global__ void long_k_verify(const uint8_t* w,const float* x,int ldx,float* y,int ldy){
    const int row=blockIdx.x*16+(threadIdx.x>>5)*2,lane=threadIdx.x&31;
    const int g=lane>>2,qoff=16+32*(g>>1)+8*(lane&3),nsh=(g&1)*4;
    float sum[2][T]={};
#pragma unroll 1
    for(int b=0;b<N/256;b++){
        const uint8_t* p=w+((size_t)row*(N/256)+b)*144;
        const LongKBlock k0=long_k_block(p,g,qoff,nsh),k1=long_k_block(p+(size_t)(N/256)*144,g,qoff,nsh);
#pragma unroll
        for(int h=0;h<2;h++){
            float4 xx[T];
#pragma unroll
            for(int t=0;t<T;t++)
                xx[t]=__ldg(reinterpret_cast<const float4*>(x+(size_t)t*ldx+256*b+8*lane)+h);
#pragma unroll
            for(int j=0;j<4;j++){
                const float v0=k0.weight(4*h+j),v1=k1.weight(4*h+j);
#pragma unroll
                for(int t=0;t<T;t++){
                    const float a=long_k_f4(xx[t],j);
                    sum[0][t]=fmaf(v0,a,sum[0][t]);
                    sum[1][t]=fmaf(v1,a,sum[1][t]);
                }
            }
        }
    }
#pragma unroll
    for(int r=0;r<2;r++){
#pragma unroll
        for(int t=0;t<T;t++){
            float v=warp_sum(sum[r][t]);
            if(!lane)y[t*ldy+row+r]=v;
        }
    }
}
#endif
