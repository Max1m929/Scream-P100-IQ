// Packed half-experts; GGML codebooks generated from pinned llama.cpp (MIT).
#include "iq_tables.inc"
struct IQWeights { uint8_t* data; int type, bytes; };
struct IQGroup {
    uint64_t g; unsigned signs; float delta,d;
    __device__ __forceinline__ float dot(const float* x)const{
        const float4 a=__ldg(reinterpret_cast<const float4*>(x));
        const float4 b=__ldg(reinterpret_cast<const float4*>(x)+1);
        const float xx[]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
    float s=0;
#pragma unroll
    for(int k=0;k<8;k++){
        float w=float(int8_t(g>>(8*k)))+delta;
        s=fmaf((signs>>k)&1 ? -w:w,xx[k],s);
    }
    return d*s;
    }
};
__device__ __forceinline__ IQGroup iq_unpack(const uint8_t* b,int t,int l){
    int i=l>>2, j=l&3;
    float d=__half2float(*reinterpret_cast<const __half*>(b));
    uint64_t g; unsigned signs=0;float delta=0;
    if(t==19){
        int h=reinterpret_cast<const uint16_t*>(b+34)[i];
        g=iq1s_grid[b[2+l]|(((h>>(3*j))&7)<<8)];
        delta=h&32768 ? -0.125f : 0.125f;
        d*=2*((h>>12)&7)+1;
    }else if(t==16){
        const uint8_t* p=b+2+i*8;
        unsigned v=p[4]|(p[5]<<8)|(p[6]<<16)|(unsigned(p[7])<<24);
        g=iq2xxs_grid[p[j]];
        signs=ksigns_iq2xs[(v>>(7*j))&127];
        d*=(0.5f+(v>>28))*0.25f;
    }else if(t==17){
        unsigned v=reinterpret_cast<const uint16_t*>(b+2)[l];
        g=iq2xs_grid[v&511]; signs=ksigns_iq2xs[v>>9];
        d*=(0.5f+((b[66+i]>>((j>>1)*4))&15))*0.25f;
    }else{
        g=iq2s_grid[b[2+l]|(((b[66+i]>>(2*j))&3)<<8)];
        signs=b[34+l];
        d*=(0.5f+((b[74+i]>>((j>>1)*4))&15))*0.25f;
    }
    return {g,signs,delta,d};
}
template<bool up,int fmt=0>
__global__ void iq_mat(IQWeights W,const int* ids,const float* x,const float* weights,float* y){
    constexpr int cols=up?LAT:FEC,rows=up?FEC:LAT;
    const int type=fmt?fmt:W.type;
    const int bytes=fmt?(fmt==16?66:fmt==17?74:fmt==19?50:82):W.bytes;
    int a=blockIdx.y,r=blockIdx.x*8+(threadIdx.x>>5),l=threadIdx.x&31;
    const auto* base=W.data+((size_t)ids[a]*rows+r)*(cols/256)*bytes;
    x+=(up?a/TK:a)*cols+8*l;
    float v=0;
#pragma unroll 1
    for(int j=0;j<cols/256;j++)v+=iq_unpack(base+j*bytes,type,l).dot(x+j*256);
    v=warp_sum(v);
    if(!l)y[a*rows+r]=up?relu2c(v):v*weights[a];
}


// Opt-in Writing-only DOWN read path (M5N_IQ_DOWN_COAL=1): same packed
// layout and bytes. One coalesced uint16 warp load per 256-value IQ block
// replaces the per-lane byte/word gathers, and the eight block scales are
// loaded once per row by lanes 0..7 and broadcast with __shfl_sync. Decode,
// fmaf order and warp_sum match iq_unpack / iq_mat<false,t>, so the output
// bits are unchanged. Prefill (iq_dispatch) is untouched.
static bool iq_down_coal = false;
template<int type>
__global__ void iq_down_coal_k(IQWeights W,const int* ids,const float* x,const float* weights,float* y){
    constexpr int cols=FEC,rows=LAT,bytes=type==16?66:type==17?74:type==19?50:82;
    const int a=blockIdx.y,r=blockIdx.x*8+(threadIdx.x>>5),l=threadIdx.x&31;
    const int nb=cols/256;
    const uint8_t* row=W.data+((size_t)ids[a]*rows+r)*nb*bytes;
    unsigned dw=0;
    if(l<nb)dw=__ldg(reinterpret_cast<const uint16_t*>(row+(size_t)l*bytes));
    const float* xa=x+(size_t)a*cols+8*l;
    float v=0;
#pragma unroll 1
    for(int j=0;j<nb;j++){
        const uint8_t* b=row+(size_t)j*bytes;
        const unsigned dh=__shfl_sync(0xffffffffu,dw,j);
        float d=__half2float(__ushort_as_half((unsigned short)dh));
        uint64_t g=0; unsigned signs=0; float delta=0;
        if(type==19){
            unsigned w=0;
            if(l<24) w=__ldg(reinterpret_cast<const uint16_t*>(b+2)+l);
            const unsigned wi=__shfl_sync(0xffffffffu,w,l>>1);
            const unsigned gi=(l&1)?(wi>>8):(wi&255u);
            const unsigned h=__shfl_sync(0xffffffffu,w,16+(l>>2));
            const int ii=l>>2,jj=l&3;
            g=iq1s_grid[gi|(((h>>(3*jj))&7u)<<8)];
            delta=(h&32768u)?-0.125f:0.125f;
            d*=2*((h>>12)&7u)+1;
        } else if(type==16){
            const unsigned w=__ldg(reinterpret_cast<const uint16_t*>(b+2)+l);
            const int ii=l>>2,jj=l&3;
            const unsigned off=ii*8+jj;
            const unsigned wg=__shfl_sync(0xffffffffu,w,off>>1);
            const unsigned gi=(off&1)?(wg>>8):(wg&255u);
            const unsigned vlo=__shfl_sync(0xffffffffu,w,4*ii+2);
            const unsigned vhi=__shfl_sync(0xffffffffu,w,4*ii+3);
            const unsigned vv=vlo|(vhi<<16);
            g=iq2xxs_grid[gi];
            signs=ksigns_iq2xs[(vv>>(7*jj))&127u];
            d*=(0.5f+(vv>>28))*0.25f;
        } else if(type==17){
            const unsigned v=__ldg(reinterpret_cast<const uint16_t*>(b+2)+l);
            unsigned w2=0;
            if(l<4) w2=__ldg(reinterpret_cast<const uint16_t*>(b+66)+l);
            const int ii=l>>2,jj=l&3;
            const unsigned sw=__shfl_sync(0xffffffffu,w2,ii>>1);
            const unsigned sb=(ii&1)?(sw>>8):(sw&255u);
            g=iq2xs_grid[v&511u];
            signs=ksigns_iq2xs[v>>9];
            d*=(0.5f+((sb>>((jj>>1)*4))&15u))*0.25f;
        } else {
            const unsigned w0=__ldg(reinterpret_cast<const uint16_t*>(b+2)+l);
            unsigned w1=0;
            if(l<8) w1=__ldg(reinterpret_cast<const uint16_t*>(b+66)+l);
            const int ii=l>>2,jj=l&3;
            const unsigned wi=__shfl_sync(0xffffffffu,w0,l>>1);
            const unsigned gi=(l&1)?(wi>>8):(wi&255u);
            const unsigned ws=__shfl_sync(0xffffffffu,w0,16+(l>>1));
            signs=(l&1)?(ws>>8):(ws&255u);
            const unsigned wh=__shfl_sync(0xffffffffu,w1,ii>>1);
            const unsigned hb=(ii&1)?(wh>>8):(wh&255u);
            const unsigned wc=__shfl_sync(0xffffffffu,w1,4+(ii>>1));
            const unsigned cb=(ii&1)?(wc>>8):(wc&255u);
            g=iq2s_grid[gi|(((hb>>(2*jj))&3u)<<8)];
            d*=(0.5f+((cb>>((jj>>1)*4))&15u))*0.25f;
        }
        v+=IQGroup{g,signs,delta,d}.dot(xa+(size_t)j*256);
    }
    v=warp_sum(v);
    if(!l)y[(size_t)a*rows+r]=v*weights[a];
}

template<bool up>
static void iq_vector(IQWeights W,int T,const int* ids,const float* x,const float* weights,float* y,cudaStream_t stream){
    dim3 grid((up?FEC:LAT)/8,T*TK);
    if(!up && iq_down_coal){
#define IQ_COAL_VEC(t) case t: iq_down_coal_k<t><<<grid,256,0,stream>>>(W,ids,x,weights,y);break
        switch(W.type){
            IQ_COAL_VEC(16); IQ_COAL_VEC(17); IQ_COAL_VEC(19); IQ_COAL_VEC(22);
            default: std::abort();
        }
#undef IQ_COAL_VEC
        return;
    }
#ifdef IQ_SPECIALIZE
#define IQ_VEC(t) case t: iq_mat<up,t><<<grid,256,0,stream>>>(W,ids,x,weights,y);break
    switch(W.type){
        IQ_VEC(16); IQ_VEC(17); IQ_VEC(19); IQ_VEC(22);
        default: std::abort();
    }
#undef IQ_VEC
#else
    iq_mat<up><<<grid,256,0,stream>>>(W,ids,x,weights,y);
#endif
}

// Q5_K: one lane per column within a 32-value scale group.
__device__ __forceinline__ float q5val(const uint8_t* b,int group,int lane){
    const auto* scales=b+4;
    int sc=group<4 ? scales[group]&63 : (scales[group+4]&15)|((scales[group-4]>>6)<<4);
    int mn=group<4 ? scales[group+4]&63 : (scales[group+4]>>4)|((scales[group]>>6)<<4);
    int q=((b[48+32*(group/2)+lane]>>(4*(group&1)))&15)|(((b[16+lane]>>group)&1)<<4);
    auto h=reinterpret_cast<const __half*>(b);
    return __half2float(h[0])*float(sc*q)-__half2float(h[1])*float(mn);
}
__global__ void q5mv(const uint8_t* w,int cols,const float* x,float* y,int act){
    int r=blockIdx.x*8+(threadIdx.x>>5),l=threadIdx.x&31;
    const auto* p=w+size_t(r)*(cols/256)*176;
    float sum=0;
    for(int j=0;j<cols/256;j++){
#ifdef IQ_Q5_PACKED
        // Every lane uses the same scale bytes; decode the three words once per block.
        const auto* b=p+176*j;
        const uint4 v=__ldg(reinterpret_cast<const uint4*>(b));
        const float d=__half2float(__ushort_as_half(v.x&65535));
        const float m=__half2float(__ushort_as_half(v.x>>16));
        const unsigned hi=b[16+l];
        const unsigned sl=v.y&0x3f3f3f3f, ml=v.z&0x3f3f3f3f;
        const unsigned sh=(v.w&0x0f0f0f0f)|((v.y>>2)&0x30303030);
        const unsigned mh=((v.w>>4)&0x0f0f0f0f)|((v.z>>2)&0x30303030);
#pragma unroll
        for(int g=0;g<8;g++){
            const int shift=(g&3)*8;
            const int sc=((g<4?sl:sh)>>shift)&63;
            const int mn=((g<4?ml:mh)>>shift)&63;
            const int q=((b[48+32*(g/2)+l]>>(4*(g&1)))&15)|(((hi>>g)&1)<<4);
            sum=fmaf(d*float(sc*q)-m*float(mn),x[256*j+32*g+l],sum);
        }
#else
#pragma unroll
        for(int g=0;g<8;g++)sum=fmaf(q5val(p+176*j,g,l),x[256*j+32*g+l],sum);
#endif
    }
    sum=warp_sum(sum);
    if(!l)y[r]=act?relu2c(sum):sum;
}
__global__ void q5expand(const uint8_t* w,float* out){
    int j=threadIdx.x;
    out[blockIdx.x*256+j]=q5val(w+blockIdx.x*176,j/32,j%32);
}

// Keep host packing and device unrolling in sync. d_tdn has room for width >=4.
#ifndef IQ_GROUP_WIDTH
#define IQ_GROUP_WIDTH 4
#endif
constexpr int iq_width=IQ_GROUP_WIDTH;
static_assert(iq_width==4 || iq_width==8 || iq_width==16);
template<bool up,int type>
__global__ void iq_group(IQWeights W,const PfTile* tiles,const int* order,
                         const float* x,const float* weights,float* y){
    constexpr int cols=up?LAT:FEC,rows=up?FEC:LAT;
    constexpr int bytes=type==16?66:type==17?74:type==19?50:82;
    PfTile tile=tiles[blockIdx.y];
    int r=blockIdx.x*8+(threadIdx.x>>5),l=threadIdx.x&31;
    const auto* base=W.data+((size_t)tile.u*rows+r)*(cols/256)*bytes;
    int a[iq_width];float v[iq_width]={};
#pragma unroll
    for(int k=0;k<iq_width;k++)a[k]=k<tile.n?order[tile.o0+k]:0;
#pragma unroll 1
    for(int j=0;j<cols/256;j++){
        auto g=iq_unpack(base+j*bytes,type,l);
#pragma unroll
        for(int k=0;k<iq_width;k++)if(k<tile.n)
            v[k]+=g.dot(x+(up?a[k]/TK:a[k])*cols+8*l+j*256);
    }
#pragma unroll
    for(int k=0;k<iq_width;k++)if(k<tile.n){
        float z=warp_sum(v[k]);
        if(!l)y[a[k]*rows+r]=up?relu2c(z):z*weights[a[k]];
    }
}
#include "iq_block.cuh"
template<bool up>
static void iq_dispatch(IQWeights w,int n,const PfTile* tiles,const int* order,
                        const float* x,const float* weights,float* y,cudaStream_t st){
    dim3 grid((up?FEC:LAT)/8,n);
#ifdef IQ_BLOCK_GEMM
#define IQ_CASE(t) case t: iq_block_gemm<up,t><<<grid,256,0,st>>>(w,tiles,order,x,weights,y);break
#else
#define IQ_CASE(t) case t: iq_group<up,t><<<grid,256,0,st>>>(w,tiles,order,x,weights,y);break
#endif
    switch(w.type){
        IQ_CASE(16); IQ_CASE(17); IQ_CASE(19); IQ_CASE(22);
        default: std::abort();
    }
#undef IQ_CASE
}

#ifndef IQ_Q5_VERIFY_RPW
#define IQ_Q5_VERIFY_RPW 1
#endif
#ifndef IQ_Q5_VERIFY_SMS
#define IQ_Q5_VERIFY_SMS 56
#endif
static_assert(IQ_Q5_VERIFY_RPW==1 || IQ_Q5_VERIFY_RPW==2 || IQ_Q5_VERIFY_RPW==4,
              "IQ_Q5_VERIFY_RPW must be 1, 2 or 4");
static_assert(IQ_Q5_VERIFY_SMS>0, "IQ_Q5_VERIFY_SMS must be positive");
template<int T>
__global__ void q5verify(const uint8_t* w,int cols,const float* x,float* y,int act,int ldx,int ldy){
#if IQ_Q5_VERIFY_RPW > 1
    // Opt-in (IQ_Q5_VERIFY_RPW=2 or 4): RPW output rows per warp share each
    // input load, while every row's Q5_K block is decoded once per lane for
    // all T target rows. The launch contract stays rows = gridDim.x * 8.
    // Groups of RPW rows are spread over a multiple of IQ_Q5_VERIFY_SMS
    // active blocks (GP100: 56 SMs), so the shorter grid stays balanced.
    constexpr int R=IQ_Q5_VERIFY_RPW;
    const int rows=gridDim.x*8;
    const int l=threadIdx.x&31;
    const int groups=rows/R;
    const int minb=(groups+7)/8;
    const int rounded=((minb+IQ_Q5_VERIFY_SMS-1)/IQ_Q5_VERIFY_SMS)*IQ_Q5_VERIFY_SMS;
    const int active=rounded<gridDim.x?rounded:gridDim.x;
    if(blockIdx.x>=active)return;
    const int q=groups/active, rem=groups%active;
    const int g0=blockIdx.x*q+(blockIdx.x<rem?blockIdx.x:rem);
    const int ng=q+(blockIdx.x<rem?1:0);
    const int warp=threadIdx.x>>5;
    if(warp>=ng)return;
    const int r=(g0+warp)*R;
    const int nb=cols/256;
    const uint8_t* p[R];
#pragma unroll
    for(int u=0;u<R;u++)p[u]=w+size_t(r+u)*nb*176;
    float sum[R][T]={};
#pragma unroll 1
    for(int j=0;j<nb;j++){
        // Keep each decoded weight in FP32 and apply it to all T rows in order.
        const uint8_t* b[R];
        float d[R],m[R];
        unsigned hi[R],sl[R],ml[R],sh[R],mh[R];
#pragma unroll
        for(int u=0;u<R;u++){
            b[u]=p[u]+176*j;
            const uint4 v=__ldg(reinterpret_cast<const uint4*>(b[u]));
            d[u]=__half2float(__ushort_as_half(v.x&65535));
            m[u]=__half2float(__ushort_as_half(v.x>>16));
            hi[u]=b[u][16+l];
            sl[u]=v.y&0x3f3f3f3f;
            ml[u]=v.z&0x3f3f3f3f;
            sh[u]=(v.w&0x0f0f0f0f)|((v.y>>2)&0x30303030);
            mh[u]=((v.w>>4)&0x0f0f0f0f)|((v.z>>2)&0x30303030);
        }
#pragma unroll
        for(int g=0;g<8;g++){
            float xv[T];
#pragma unroll
            for(int t=0;t<T;t++)
                xv[t]=__ldg(x+t*ldx+256*j+32*g+l);
            const int shift=(g&3)*8;
#pragma unroll
            for(int u=0;u<R;u++){
                const int sc=((g<4?sl[u]:sh[u])>>shift)&63;
                const int mn=((g<4?ml[u]:mh[u])>>shift)&63;
                const int qi=((b[u][48+32*(g/2)+l]>>(4*(g&1)))&15)|(((hi[u]>>g)&1)<<4);
                const float weight=d[u]*float(sc*qi)-m[u]*float(mn);
#pragma unroll
                for(int t=0;t<T;t++)
                    sum[u][t]=fmaf(weight,xv[t],sum[u][t]);
            }
        }
    }
#pragma unroll
    for(int u=0;u<R;u++){
#pragma unroll
        for(int t=0;t<T;t++){
            const float v=warp_sum(sum[u][t]);
            if(!l)y[t*ldy+r+u]=act?relu2c(v):v;
        }
    }
#else
    int r=blockIdx.x*8+(threadIdx.x>>5),l=threadIdx.x&31;
    const auto* p=w+size_t(r)*(cols/256)*176;
    float sum[T]={};
    for(int j=0;j<cols/256;j++){

        // Every lane uses the same scale bytes; decode the three words once per block.
        const auto* b=p+176*j;
        const uint4 v=__ldg(reinterpret_cast<const uint4*>(b));
        const float d=__half2float(__ushort_as_half(v.x&65535));
        const float m=__half2float(__ushort_as_half(v.x>>16));
        const unsigned hi=b[16+l];
        const unsigned sl=v.y&0x3f3f3f3f, ml=v.z&0x3f3f3f3f;
        const unsigned sh=(v.w&0x0f0f0f0f)|((v.y>>2)&0x30303030);
        const unsigned mh=((v.w>>4)&0x0f0f0f0f)|((v.z>>2)&0x30303030);
#pragma unroll
        for(int g=0;g<8;g++){
            const int shift=(g&3)*8;
            const int sc=((g<4?sl:sh)>>shift)&63;
            const int mn=((g<4?ml:mh)>>shift)&63;
            const int q=((b[48+32*(g/2)+l]>>(4*(g&1)))&15)|(((hi>>g)&1)<<4);
            const float weight=d*float(sc*q)-m*float(mn);
#pragma unroll
            for(int t=0;t<T;t++)
                sum[t]=fmaf(weight,x[t*ldx+256*j+32*g+l],sum[t]);
        }
    }
#pragma unroll
    for(int t=0;t<T;t++){
        const float v=warp_sum(sum[t]);
        if(!l)y[t*ldy+r]=act?relu2c(v):v;
    }
#endif
}
