// Fixed-shape front end. The two line stores have the same logical depth
// as the scalar version. FIFOs pass packed pixels between concurrent filters.
#include <hls_stream.h>
#include <ap_int.h>
struct FrontPixel { byte lane[16]; };
struct Rgb { byte lane[3]; };

// Two signed weights share one signed pixel. The low product occupies a
// signed 17-bit field; its sign contributes a borrow to the high field.
static void pair_mac(byte x, byte lo, byte hi, int &a, int &b) {
#pragma HLS INLINE
    ap_int<26> packed = int(hi)*131072 + int(lo);
    ap_int<34> prod = packed * ap_int<8>(x);
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
    ap_int<17> lower=prod.range(16,0);
    a+=int(lower);
    b+=int(prod>>17)+(lower<0);
}

template<int LayerNo,int Count>
static byte front_quant(int ch,int sum) {
#pragma HLS INLINE
    // Unrolled constant indices keep the main network's 8009-entry
    // coefficient tables out of this three-layer front end.
    wide k=0,j=0;
    for(int i=0;i<Count;i++) {
#pragma HLS UNROLL
        if(i==ch) {
            k=K[layer[LayerNo].coeff+i];
            j=J[layer[LayerNo].coeff+i];
        }
    }
    return clamp(rounded<22>(sum*k+j),layer[LayerNo].low,layer[LayerNo].high);
}

static void front_rgb(const byte *in,const byte kernel[16][3][9],hls::stream<FrontPixel> &out) {
#pragma HLS INLINE off
    Rgb rows[3][192];
#pragma HLS BIND_STORAGE variable=rows type=ram_1p impl=lutram
    int row=0;
    for(int y=0;y<128;y++) {
        // Load rows through 2*y+1, retaining the previous row for the next window.
        int end=y*2+1;
        for(;row<=end;row++) {
            for(int x=0;x<192;x++) {
                Rgb rgb;
                for(int c=0;c<3;c++) {
#pragma HLS PIPELINE II=1
                    rgb.lane[c]=in[(row*192+x)*3+c];
                }
                rows[row%3][x]=rgb;
            }
        }
        for(int x=0;x<96;x++) {
            FrontPixel pixel;
            for(int base=0;base<16;base+=4) {
                int sums[4]={};
#pragma HLS ARRAY_PARTITION variable=sums complete
                for(int t=0;t<9;t++) {
#pragma HLS PIPELINE II=1
                    int iy=y*2+t/3-1, ix=x*2+t%3-1;
                    Rgb rgb={};
                    if(iy>=0 && ix>=0 && ix<192) rgb=rows[iy%3][ix];
                    for(int p=0;p<4;p+=2) {
#pragma HLS UNROLL
                        for(int c=0;c<3;c++) {
#pragma HLS UNROLL
                            pair_mac(rgb.lane[c],kernel[base+p][c][t],kernel[base+p+1][c][t],sums[p],sums[p+1]);
                        }
                    }
                }
                for(int p=0;p<4;p++) {
#pragma HLS PIPELINE II=1
                    pixel.lane[base+p]=front_quant<0,16>(base+p,sums[p]);
                }
            }
            out.write(pixel);
        }
    }
}

static void front_depth(hls::stream<FrontPixel> &in,const byte kernel[9][16],hls::stream<FrontPixel> &out) {
#pragma HLS INLINE off
    FrontPixel ring[3][96];
#pragma HLS BIND_STORAGE variable=ring type=ram_1p impl=lutram
    for(int y=0;y<=128;y++) {
        if(y<128) {
            for(int x=0;x<96;x++) {
#pragma HLS PIPELINE II=1
                ring[y%3][x]=in.read();
            }
        }
        if(y==0) continue;
        for(int x=0;x<96;x++) {
            int sums[16]={};
#pragma HLS ARRAY_PARTITION variable=sums complete
            for(int t=0;t<9;t++) {
#pragma HLS PIPELINE II=1
                int iy=y-2+t/3, ix=x-1+t%3;
                FrontPixel v={};
                if(iy>=0 && iy<128 && ix>=0 && ix<96) v=ring[iy%3][ix];
                for(int c=0;c<16;c++) {
#pragma HLS UNROLL
                    int16_t product=v.lane[c]*kernel[t][c];
#pragma HLS BIND_OP variable=product op=mul impl=dsp
                    sums[c]+=product;
                }
            }
            FrontPixel pixel;
            for(int c=0;c<16;c++) {
#pragma HLS PIPELINE II=1
                pixel.lane[c]=front_quant<1,16>(c,sums[c]);
            }
            out.write(pixel);
        }
    }
}

static void front_project(hls::stream<FrontPixel> &in,const byte kernel[8][16],byte *output) {
#pragma HLS INLINE off
    for(int pos=0;pos<128*96;pos++) {
        FrontPixel v=in.read();
        int sums[8]={};
#pragma HLS ARRAY_PARTITION variable=sums complete
        for(int c=0;c<16;c++) {
#pragma HLS PIPELINE II=1
            for(int p=0;p<8;p+=2) {
#pragma HLS UNROLL
                pair_mac(v.lane[c],kernel[p][c],kernel[p+1][c],sums[p],sums[p+1]);
            }
        }
        for(int oc=0;oc<8;oc++) {
#pragma HLS PIPELINE II=1
            output[pos*8+oc]=front_quant<2,8>(oc,sums[oc]);
        }
    }
}
static void front_flow(const byte *input,byte *output,const byte rgb[16][3][9],
                       const byte dw[9][16],const byte pw[8][16]) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<FrontPixel> a("rgb_to_dw"),b("dw_to_pw");
#pragma HLS STREAM variable=a depth=4
#pragma HLS STREAM variable=b depth=4
    front_rgb(input,rgb,a);
    front_depth(a,dw,b);
    front_project(b,pw,output);
}
static void front(bool enable,const byte *input,byte *output,const byte *weights) {
#pragma HLS INLINE off
    if(!enable) return;
    byte rgb[16][3][9],dw[9][16],pw[8][16];
#pragma HLS ARRAY_PARTITION variable=rgb complete dim=1
#pragma HLS ARRAY_PARTITION variable=rgb complete dim=2
#pragma HLS ARRAY_PARTITION variable=dw complete dim=2
#pragma HLS ARRAY_PARTITION variable=pw complete dim=1
    for(int i=0;i<432;i++) rgb[i/27][(i/9)%3][i%9]=weights[i];
    for(int i=0;i<144;i++) dw[i%9][i/9]=weights[432+i];
    for(int i=0;i<128;i++) pw[i/16][i%16]=weights[576+i];
    front_flow(input,output,rgb,dw,pw);
}
