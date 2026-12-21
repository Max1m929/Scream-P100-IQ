#ifdef IQ_BLOCK_GEMM
// 8 output rows x up to 4 routed tokens, K=256 per iteration.
// Shared X is transposed so each warp reads one consecutive bank per lane.
// Only the exact IQ lattice is reconstructed with half2. Scaling, activations
// and dot products stay FP32, with the original eight-term shuffle order.
template<bool up,int type>
__global__ void iq_block_gemm(IQWeights W,const PfTile* tiles,const int* order,
                              const float* x,const float* weights,float* y){
    constexpr int cols=up?LAT:FEC,rows=up?FEC:LAT;
    constexpr int bytes=type==16?66:type==17?74:type==19?50:82;
    static_assert(iq_width==4);
    __shared__ float X[4][8][32];
    const PfTile tile=tiles[blockIdx.y];
    const int tid=threadIdx.x,l=tid&31,r=blockIdx.x*8+(tid>>5);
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
            const int h=(segment&1)*4,b=segment>>1;
            X[col][h][b]=v.x;X[col][h+1][b]=v.y;
            X[col][h+2][b]=v.z;X[col][h+3][b]=v.w;
        }
        const auto g=iq_unpack(base+j*bytes,type,l);
        float w[8];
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
        __syncthreads();
#pragma unroll
        for(int k=0;k<4;k++)if(k<tile.n){
            float z=0;
#pragma unroll
            for(int i=0;i<8;i++)z=fmaf(w[i],X[k][i][l],z);
            sum[k]+=g.d*z;
        }
    }
#pragma unroll
    for(int k=0;k<4;k++)if(k<tile.n){
        const float z=warp_sum(sum[k]);
        if(!l)y[a[k]*rows+r]=up?relu2c(z):z*weights[a[k]];
    }
}
#endif
