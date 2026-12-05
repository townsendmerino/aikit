// fp4_scales_pin.c: the oracle for internal/ggmltab's TestFP4Scales_matchGGMLSource. It prints, for every
// input byte 0..255, the f32 bits of ggml_e8m0_to_fp32_half and ggml_ue4m3_to_fp32, copied verbatim from
// llama.cpp's ggml/src/ggml-impl.h. The test pins the SHA-256 of each column, read as little-endian u32s:
//
//   gcc -O0 -o /tmp/fp4pin scripts/oracle/fp4_scales_pin.c -lm && /tmp/fp4pin | python3 -c '
//   import sys, hashlib; L = [l.split() for l in sys.stdin]
//   for c in (0, 1): print(hashlib.sha256(b"".join(int(x[c], 16).to_bytes(4, "little") for x in L)).hexdigest())'
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
static inline float e8(uint8_t x){uint32_t bits; if(x<2) bits=0x00200000<<x; else bits=(uint32_t)(x-1)<<23; float r; memcpy(&r,&bits,4); return r;}
static inline float ue(uint8_t x){ if(x==0||x==0x7F) return 0.0f; int exp=(x>>3)&0xF; int man=x&7; float raw; if(exp==0) raw=ldexpf((float)man,-9); else raw=ldexpf(1.0f+(float)man/8.0f,exp-7); return raw*0.5f;}
int main(){ for(int i=0;i<256;i++){float a=e8(i),b=ue(i);uint32_t ua,ub;memcpy(&ua,&a,4);memcpy(&ub,&b,4);printf("%08x %08x\n",ua,ub);} }
