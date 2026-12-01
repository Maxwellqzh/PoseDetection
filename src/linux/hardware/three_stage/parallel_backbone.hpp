// Concurrent channels mirror Posenet hls_stream_loop_light. Expansion and
// projection take turns using the same 8x8 MAC array and packed weight banks.
constexpr int pe = 8, simd = 8, dw_lanes = 16;
using packed8 = uint64_t;
static void load_matrix(const byte *weights, const Layer &l, int offset, packed8 bank[pe][1800]) {
#pragma HLS INLINE off
    for(int oc=0;oc<l.oc;oc++) {
        for(int group=0;group<l.c/simd;group++) {
            packed8 word=0;
            for(int lane=0;lane<simd;lane++) {
#pragma HLS PIPELINE II=1
                byte v=weights[l.weights+oc*l.c+group*simd+lane];
                word |= packed8(uint8_t(v))<<(8*lane);
            }
            bank[oc%pe][offset+(oc/pe)*(l.c/simd)+group]=word;
        }
    }
}
static void pointwise(const byte input[480], const packed8 bank[pe][1800], int start,
                      int groups,int sums[pe]) {
#pragma HLS INLINE off
    for(int p=0;p<pe;p++) {
#pragma HLS UNROLL
        sums[p]=0;
    }
    for(int g=0;g<groups;g++) {
#pragma HLS PIPELINE II=1
        for(int p=0;p<pe;p++) {
#pragma HLS UNROLL
            packed8 w=bank[p][start+g];
            int dot=0;
            for(int lane=0;lane<simd;lane++) {
#pragma HLS UNROLL
                int16_t product=input[g*simd+lane]*byte(w>>(lane*8));
#pragma HLS BIND_OP variable=product op=mul impl=dsp
                dot+=product;
            }
            sums[p]+=dot;
        }
    }
}
static void backbone(bool enable,const byte *input,byte *output,const byte *weights) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION instances=pointwise limit=1 function
    if(!enable) return;
#ifdef POSE_SINGLE
    int feature[49152];
#else
    int feature[2][49152];
#endif
#pragma HLS BIND_STORAGE variable=feature type=ram_2p impl=bram
    packed8 bank[pe][1800];
#pragma HLS ARRAY_PARTITION variable=bank complete dim=1
    packed8 ring[2][864];
#pragma HLS ARRAY_PARTITION variable=ring complete dim=1
    byte dw[9][480];
#pragma HLS ARRAY_RESHAPE variable=dw cyclic factor=16 dim=2
    byte pixel[480];
#pragma HLS ARRAY_RESHAPE variable=pixel cyclic factor=8 dim=1
    int sums[pe];
#pragma HLS ARRAY_PARTITION variable=sums complete
    for(int block=0;block<16;block++) {
        int base=3+3*block;
        const Layer a=layer[base],b=layer[base+1],c=layer[base+2];
        int project_offset=(a.c/simd)*(a.oc/pe);
        load_matrix(weights,a,0,bank);
        load_matrix(weights,c,project_offset,bank);
        for(int ch=0;ch<b.c;ch++)
            for(int tap=0;tap<9;tap++) dw[tap][ch]=weights[b.weights+9*ch+tap];
        int next_row=0;
#ifdef POSE_SINGLE
        // Block 10 expands 32->48 channels at the same resolution.
        // Preserve its unread input at offset zero and move its output to the tail.
        int *src_feature=feature+(block==10 ? 20000 : 0);
        int *dst_feature=feature+(block==9 ? 20000 : 0);
#else
        int *src_feature=feature[block%2];
        int *dst_feature=feature[1-block%2];
#endif
        for(int y=0;y<b.oh;y++) {
            for(;next_row<a.h && next_row<=y*b.stride+1;next_row++) {
                for(int x=0;x<a.w;x++) {
                    int pos=(next_row*a.w+x)*a.c;
                    for(int ic=0;ic<a.c;ic++) {
#pragma HLS PIPELINE II=1
                        pixel[ic]=block==0 ? input[pos+ic] : encode(src_feature[pos+ic],layer[base-1]);
                    }
                    for(int oc=0;oc<a.oc;oc+=pe) {
                        pointwise(pixel,bank,(oc/pe)*(a.c/simd),a.c/simd,sums);
                        packed8 word=0;
                        for(int p=0;p<pe;p++) {
#pragma HLS PIPELINE II=1
                            word |= packed8(uint8_t(quant(a,oc+p,sums[p])))<<(8*p);
                        }
                        ring[(oc/8)%2][(next_row%3)*288+x*(a.oc/16)+oc/16]=word;
                    }
                }
            }
            for(int x=0;x<b.ow;x++) {
                for(int ch=0;ch<b.c;ch+=dw_lanes) {
                    int acc[dw_lanes]={};
#pragma HLS ARRAY_PARTITION variable=acc complete
                    for(int tap=0;tap<9;tap++) {
#pragma HLS PIPELINE II=1
                        int iy=y*b.stride+tap/3-1, ix=x*b.stride+tap%3-1;
                        bool inside=iy>=0 && iy<b.h && ix>=0 && ix<b.w;
                        int addr=(iy%3)*288+ix*(b.c/16)+ch/16;
                        packed8 lo=inside ? ring[0][addr] : 0;
                        packed8 hi=inside ? ring[1][addr] : 0;
                        for(int p=0;p<dw_lanes;p++) {
#pragma HLS UNROLL
                            int16_t prod=byte((p<8 ? lo : hi)>>(8*(p%8)))*dw[tap][ch+p];
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
                            acc[p]+=prod;
                        }
                    }
                    for(int p=0;p<dw_lanes;p++) {
#pragma HLS PIPELINE II=1
                        pixel[ch+p]=quant(b,ch+p,acc[p]);
                    }
                }
                for(int oc=0;oc<c.oc;oc+=pe) {
                    pointwise(pixel,bank,project_offset+(oc/pe)*(c.c/simd),c.c/simd,sums);
                    for(int p=0;p<pe;p++) {
#pragma HLS PIPELINE II=1
                        int ch=oc+p,pos=(y*c.w+x)*c.oc+ch;
                        wide fixed=rounded<18>(sums[p]*K[c.coeff+ch]+J[c.coeff+ch]);
                        if(c.skip) fixed+=src_feature[pos];
                        if(block==15) output[pos]=encode(fixed,c);
                        else dst_feature[pos]=fixed;
                    }
                }
            }
        }
    }
}
