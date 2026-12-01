// NHWC activations. All addresses supplied by PS select one ping-pong slot.
#include <cstdint>
using byte = int8_t;
using wide = long long;
struct Layer {
    int c,h,w,oc,oh,ow,k,stride,weights,coeff,low,high;
    wide inv;
    int skip;
};
#include "network.hpp"

template<int bits> static wide rounded(wide value) {
    wide floor = value >> bits;
    wide remainder = value & ((1LL<<bits)-1);
    wide half = 1LL<<(bits-1);
    return floor + (remainder>half || (remainder==half && (floor&1)));
}
static byte clamp(wide x, int low, int high) {
    return x<low ? low : (x>high ? high : x);
}
static byte quant(const Layer &l,int ch,int sum) {
    return clamp(rounded<22>(sum*K[l.coeff+ch]+J[l.coeff+ch]),l.low,l.high);
}
static byte encode(int fixed, const Layer &previous) {
    return clamp(rounded<38>(fixed*previous.inv),-128,127);
}

#ifdef POSE_FRONT_PIPE
#include "stream_front.hpp"
#else
static void front(bool enable,const byte *input,byte *output,const byte *weights) {
#pragma HLS INLINE off
    if (!enable) return;
    const Layer a=layer[0], b=layer[1], c=layer[2];
    byte filters[704];
    for(int i=0;i<704;i++) filters[i]=weights[i];
    byte ring[3][96][16];
    byte rgb[3][192][3];
    int last=-1;
    for(int y=0;y<=128;y++) {
        if(y<128) {
            for(int iy=last+1;iy<=2*y+1;iy++) {
                for(int i=0;i<576;i++) rgb[iy%3][i/3][i%3]=input[iy*576+i];
            }
            last=2*y+1;
            for(int x=0;x<96;x++) for(int ch=0;ch<16;ch++) {
                int sum=0;
                for(int ky=0;ky<3;ky++) for(int kx=0;kx<3;kx++) {
                    int iy=2*y+ky-1, ix=2*x+kx-1;
                    if(iy>=0 && ix>=0 && ix<192)
                        for(int ic=0;ic<3;ic++) sum+=rgb[iy%3][ix][ic]*filters[(ch*3+ic)*9+ky*3+kx];
                }
                ring[y%3][x][ch]=quant(a,ch,sum);
            }
        }
        if(y==0) continue;
        int oy=y-1;
        for(int x=0;x<96;x++) {
            byte pixel[16];
            for(int ch=0;ch<16;ch++) {
                int sum=0;
                for(int ky=0;ky<3;ky++) for(int kx=0;kx<3;kx++) {
                    int iy=oy+ky-1,ix=x+kx-1;
                    if(iy>=0 && iy<128 && ix>=0 && ix<96)
                        sum+=ring[iy%3][ix][ch]*filters[b.weights+ch*9+ky*3+kx];
                }
                pixel[ch]=quant(b,ch,sum);
            }
            for(int oc=0;oc<8;oc++) {
                int sum=0;
                for(int ch=0;ch<16;ch++) sum+=pixel[ch]*filters[c.weights+oc*16+ch];
                output[(oy*96+x)*8+oc]=quant(c,oc,sum);
            }
        }
    }
}

#endif

#if defined(POSE_FAST)
#include "fast_backbone.hpp"
#elif defined(POSE_PARALLEL_BACKBONE)
#include "parallel_backbone.hpp"
#else
static void backbone(bool enable,const byte *input,byte *output,const byte *weights) {
#pragma HLS INLINE off
    if(!enable) return;
    int feature[2][49152];
#pragma HLS BIND_STORAGE variable=feature type=ram_2p impl=bram
    byte ring[3][4608], expand_w[38400], dw_w[4320], project_w[76800];
    byte pixel[160],depth[480];
    for(int block=0;block<16;block++) {
        int base=3+3*block;
        const Layer a=layer[base],b=layer[base+1],c=layer[base+2];
        for(int i=0;i<a.c*a.oc;i++) expand_w[i]=weights[a.weights+i];
        for(int i=0;i<b.oc*9;i++) dw_w[i]=weights[b.weights+i];
        for(int i=0;i<c.c*c.oc;i++) project_w[i]=weights[c.weights+i];
        int read=block%2, write=1-read, next_row=0;
        for(int y=0;y<b.oh;y++) {
            for(;next_row<a.h && next_row<=b.stride*y+1;next_row++) {
                for(int x=0;x<a.w;x++) {
                    int pos=(next_row*a.w+x)*a.c;
                    for(int ic=0;ic<a.c;ic++)
                        pixel[ic]=block==0 ? input[pos+ic] : encode(feature[read][pos+ic],layer[base-1]);
                    for(int oc=0;oc<a.oc;oc++) {
                        int sum=0;
                        for(int ic=0;ic<a.c;ic++) sum+=pixel[ic]*expand_w[oc*a.c+ic];
                        ring[next_row%3][x*a.oc+oc]=quant(a,oc,sum);
                    }
                }
            }
            for(int x=0;x<b.ow;x++) {
                for(int ch=0;ch<b.c;ch++) {
                    int sum=0;
                    for(int ky=0;ky<3;ky++) for(int kx=0;kx<3;kx++) {
                        int iy=y*b.stride+ky-1,ix=x*b.stride+kx-1;
                        if(iy>=0 && iy<b.h && ix>=0 && ix<b.w)
                            sum+=ring[iy%3][ix*b.c+ch]*dw_w[ch*9+ky*3+kx];
                    }
                    depth[ch]=quant(b,ch,sum);
                }
                for(int oc=0;oc<c.oc;oc++) {
                    int sum=0;
                    for(int ch=0;ch<c.c;ch++) sum+=depth[ch]*project_w[oc*c.c+ch];
                    int pos=(y*c.w+x)*c.oc+oc;
                    wide fixed=rounded<18>(sum*K[c.coeff+oc]+J[c.coeff+oc]);
                    if(c.skip) fixed+=feature[read][pos];
                    if(block==15) output[pos]=encode(fixed,c);
                    else feature[write][pos]=fixed;
                }
            }
        }
    }
}
#endif
static void head(bool enable,const byte *input,float *output,const byte *weights) {
#pragma HLS INLINE off
    if(!enable) return;
    const Layer l=layer[51];
    byte data[48][160], joint[48], coeff[160];
    for(int i=0;i<7680;i++) data[i/160][i%160]=input[i];
    byte projection[48][448];
    for(int i=0;i<48*448;i++) projection[i/448][i%448]=weights[projection_address+i];
    for(int j=0;j<17;j++) {
        for(int ic=0;ic<160;ic++) coeff[ic]=weights[l.weights+j*160+ic];
        for(int p=0;p<48;p++) {
            int sum=0;
            for(int ic=0;ic<160;ic++) sum+=data[p][ic]*coeff[ic];
            joint[p]=quant(l,j,sum);
        }
        for(int bin=0;bin<448;bin++) {
            int sum=0;
            for(int p=0;p<48;p++) sum+=joint[p]*projection[p][bin];
            output[j*448+bin]=sum*projection_scale;
        }
    }
}
extern "C" void pose_round(unsigned mask,const byte *rgb,byte *front_out,const byte *front_in,
                            byte *back_out,const byte *back_in,float *logits,
                            const byte *wf,const byte *wb,const byte *wh) {
#pragma HLS INTERFACE m_axi port=rgb bundle=front_read offset=slave
#pragma HLS INTERFACE m_axi port=front_out bundle=front_write offset=slave
#pragma HLS INTERFACE m_axi port=front_in bundle=back_read offset=slave
#pragma HLS INTERFACE m_axi port=back_out bundle=back_write offset=slave
#pragma HLS INTERFACE m_axi port=back_in bundle=head_read offset=slave
#pragma HLS INTERFACE m_axi port=logits bundle=head_write offset=slave
#pragma HLS INTERFACE m_axi port=wf bundle=front_read offset=slave
#pragma HLS INTERFACE m_axi port=wb bundle=back_read offset=slave
#pragma HLS INTERFACE m_axi port=wh bundle=head_read offset=slave
#pragma HLS INTERFACE s_axilite port=mask bundle=control
#pragma HLS INTERFACE s_axilite port=rgb bundle=control
#pragma HLS INTERFACE s_axilite port=front_out bundle=control
#pragma HLS INTERFACE s_axilite port=front_in bundle=control
#pragma HLS INTERFACE s_axilite port=back_out bundle=control
#pragma HLS INTERFACE s_axilite port=back_in bundle=control
#pragma HLS INTERFACE s_axilite port=logits bundle=control
#pragma HLS INTERFACE s_axilite port=wf bundle=control
#pragma HLS INTERFACE s_axilite port=wb bundle=control
#pragma HLS INTERFACE s_axilite port=wh bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
#pragma HLS DATAFLOW
    front(mask&1,rgb,front_out,wf);
    backbone(mask&2,front_in,back_out,wb);
    head(mask&4,back_in,logits,wh);
}
