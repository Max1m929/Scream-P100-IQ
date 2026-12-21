#include "ggml.h"
#include <cstring>
#include <stdexcept>
extern "C" void unpack(unsigned type,const void* src,float* dst,int64_t n){
    if(type==0){std::memcpy(dst,src,n*sizeof(float));return;}
    const auto* t=ggml_get_type_traits((ggml_type)type);
    if(!t->to_float || n%t->blck_size) throw std::runtime_error("invalid dense weight");
    t->to_float(src,dst,n);
}
