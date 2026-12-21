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
