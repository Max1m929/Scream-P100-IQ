#ifdef IQ_BLOCK_GEMM
// 8 output rows x up to 4 routed tokens, K=256 per iteration.
#ifdef IQ_LATTICE_UNPACK
// IQ_LATTICE_UNPACK (compile-time opt-in, prefill iq_block_gemm only):
// Reconstruct each IQ lattice value directly from its grid byte without a
// float sign select and multiply. IQ1 (type 19) has signs == 0 and keeps
// u + delta; IQ2 types (16/17/22) have delta == 0 and set the FP32 sign bit
// from g.signs instead of multiplying by +-1. Grid bytes still come from
// iq_unpack and the existing codebook; no extra table or weight copy is used.
// signs == 0 or delta == 0 holds for every valid lane group, so the decoded
// weight bits are unchanged. Takes precedence over IQ_LATTICE_HALF2 when
// both are defined. Unset = old code.
#endif
// Shared X is transposed so each warp reads one consecutive bank per lane.
// Only the exact IQ lattice is reconstructed with half2. Scaling, activations
// and dot products stay FP32, with the original eight-term shuffle order.
template<bool up,int type>
__global__ void iq_block_gemm(IQWeights W,const PfTile* tiles,const int* order,
                              const float* x,const float* weights,float* y){
    constexpr int cols=up?LAT:FEC,rows=up?FEC:LAT;
    constexpr int bytes=type==16?66:type==17?74:type==19?50:82;
    static_assert(iq_width==4);
#ifdef IQ_BLOCK_X_SWIZZLE
    // Opt-in X layout: the same 4 KiB as 4 x 64 float4 chunks, swizzled by
    // c ^ (c >> 3). Every 8-thread STS.128/LDS.128 phase touches all 32 banks
    // once; chunk 2*l holds columns 8*l..8*l+3 and 2*l+1 the next four.
    __shared__ float4 X[4][64];
#else
    __shared__ float X[4][8][32];
#endif
    const PfTile tile=tiles[blockIdx.y];
    const int tid=threadIdx.x,l=tid&31,r=blockIdx.x*8+(tid>>5);
#ifdef IQ_BLOCK_X_SWIZZLE
    const int c0=2*l,c1=c0+1;
    const int sx0=c0^(c0>>3),sx1=c1^(c1>>3);
#endif
    const auto* base=W.data+((size_t)tile.u*rows+r)*(cols/256)*bytes;
    int a[4];float sum[4]={};
#pragma unroll
    for(int k=0;k<4;k++)a[k]=k<tile.n?order[tile.o0+k]:0;
#pragma unroll 1
    for(int j=0;j<cols/256;j++){
        const int col=tid>>6,segment=tid&63;
        if(j) __syncthreads();
        if(col<tile.n){
            const int id=order[tile.o0+col];
            const float4 v=__ldg(reinterpret_cast<const float4*>(x+(up?id/TK:id)*cols+j*256)+segment);
#ifdef IQ_BLOCK_X_SWIZZLE
            X[col][segment^(segment>>3)]=v;
#else
            const int h=(segment&1)*4,b=segment>>1;
            X[col][h][b]=v.x;X[col][h+1][b]=v.y;
            X[col][h+2][b]=v.z;X[col][h+3][b]=v.w;
#endif
        }
        const auto g=iq_unpack(base+j*bytes,type,l);
        float w[8];
#ifdef IQ_LATTICE_UNPACK
#pragma unroll
        for(int i=0;i<8;i++){
            const float u=float(int8_t(g.g>>(8*i)));
            // IQ1 has zero signs, IQ2 has zero delta (see iq_unpack).
            if constexpr(type==19) w[i]=u+g.delta;
            else w[i]=__uint_as_float(__float_as_uint(u)^(((g.signs>>i)&1u)<<31));
        }
#else
#pragma unroll
        for(int i=0;i<8;i+=2){
            const float u=float(int8_t(g.g>>(8*i))),v=float(int8_t(g.g>>(8*i+8)));
            const float su=(g.signs>>i)&1?-1.f:1.f,sv=(g.signs>>(i+1))&1?-1.f:1.f;
#ifdef IQ_LATTICE_HALF2
            // IQ1 has zero sign mask, IQ2 has zero delta. All values are
            // small integers or multiples of 1/8, exactly representable.
            const auto pair=__hfma2(__floats2half2_rn(u,v),__floats2half2_rn(su,sv),__float2half2_rn(g.delta));
            const float2 f=__half22float2(pair);
            w[i]=f.x;w[i+1]=f.y;
#else
            w[i]=su*(u+g.delta);w[i+1]=sv*(v+g.delta);
#endif
        }
#endif
        __syncthreads();
#pragma unroll
        for(int k=0;k<4;k++)if(k<tile.n){
#ifdef IQ_BLOCK_X_SWIZZLE
            const float4 xa=X[k][sx0],xb=X[k][sx1];
            float z=0;
            z=fmaf(w[0],xa.x,z);z=fmaf(w[1],xa.y,z);
            z=fmaf(w[2],xa.z,z);z=fmaf(w[3],xa.w,z);
            z=fmaf(w[4],xb.x,z);z=fmaf(w[5],xb.y,z);
            z=fmaf(w[6],xb.z,z);z=fmaf(w[7],xb.w,z);
            sum[k]+=g.d*z;
#else
            float z=0;
#pragma unroll
            for(int i=0;i<8;i++)z=fmaf(w[i],X[k][i][l],z);
            sum[k]+=g.d*z;
#endif
        }
    }
#pragma unroll
    for(int k=0;k<4;k++)if(k<tile.n){
        const float z=warp_sum(sum[k]);
        if(!l)y[a[k]*rows+r]=up?relu2c(z):z*weights[a[k]];
    }
}
#endif
