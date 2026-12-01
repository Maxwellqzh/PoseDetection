// The feature store is shared across all 16 blocks. Matrices retain their
// deployed byte ordering in DDR; a burst loader scatters words into 16 banks.
using Word = uint64_t;
constexpr int lanes=16, inputs=8;
static void fetch_matrix(const byte *weights,const Layer &l,int offset,Word bank[lanes][900]) {
#pragma HLS INLINE off
    Word word=0;
    int ch=0,group=0,tile=0;
    const int groups=l.c/inputs;
    for(int i=0;i<l.c*l.oc;i++) {
#pragma HLS PIPELINE II=1
        word=(word>>8)|(Word(uint8_t(weights[l.weights+i]))<<56);
        if((i&7)==7) {
            bank[ch][offset+tile+group]=word;
            if(++group==groups) {
                group=0;
                if(++ch==lanes) {ch=0;tile+=groups;}
            }
        }
    }
}
// Flatten the output and input channel tiles so there is a single pipeline
// fill per pixel. All 16 rows see the same 8 input activations each iteration.
static void matrix_pixel(const byte pixel[480],const Word bank[lanes][900],
                         int start,int cin,int cout,int result[480]) {
#pragma HLS INLINE off
    int acc[lanes];
#pragma HLS ARRAY_PARTITION variable=acc complete
    int g=0,oc=0;
    int groups=cin/inputs, count=groups*(cout/lanes);
    for(int i=0;i<count;i++) {
#pragma HLS PIPELINE II=1
        for(int p=0;p<lanes;p++) {
#pragma HLS UNROLL
            Word w=bank[p][start+i];
            int dot=0;
            for(int k=0;k<inputs;k++) {
#pragma HLS UNROLL
                int16_t prod=pixel[g*inputs+k]*byte(w>>(8*k));
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
                dot+=prod;
            }
            int sum=(g==0?0:acc[p])+dot;
            acc[p]=sum;
            if(g+1==groups) result[oc+p]=sum;
        }
        if(++g==groups) {g=0;oc+=lanes;}
    }
}
struct Affine { int k; wide bias; };
static void fetch_affine(const Layer &l,Affine table[480]) {
#pragma HLS INLINE off
    for(int i=0;i<l.oc;i++) {
#pragma HLS PIPELINE II=1
        table[i]={int(K[l.coeff+i]),J[l.coeff+i]};
    }
}
static byte act(const Layer &l,const Affine &a,int sum) {
#pragma HLS INLINE
    return clamp(rounded<22>(wide(sum)*a.k+a.bias),l.low,l.high);
}
static void backbone(bool enable,const byte *input,byte *output,const byte *weights) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION instances=matrix_pixel limit=1 function
    if(!enable) return;
    int feature[49152];
#pragma HLS BIND_STORAGE variable=feature type=ram_2p impl=bram
    Word bank[lanes][900];
#pragma HLS ARRAY_PARTITION variable=bank complete dim=1
    Word ring[2][864];
#pragma HLS ARRAY_PARTITION variable=ring complete dim=1
    Word dw[2][270];
#pragma HLS ARRAY_PARTITION variable=dw complete dim=1
    byte pixel[480];
#pragma HLS ARRAY_RESHAPE variable=pixel cyclic factor=8 dim=1
    int result[480];
#pragma HLS ARRAY_PARTITION variable=result cyclic factor=16 dim=1
    Affine ka[480],kb[480],kc[480];
#pragma HLS ARRAY_PARTITION variable=ka cyclic factor=8 dim=1
#pragma HLS ARRAY_PARTITION variable=kb cyclic factor=8 dim=1
    for(int block=0;block<16;block++) {
        int base=3+3*block;
        const Layer a=layer[base],b=layer[base+1],c=layer[base+2];
        int offset=(a.oc/16)*(a.c/8);
        fetch_matrix(weights,a,0,bank);
        fetch_matrix(weights,c,offset,bank);
        fetch_affine(a,ka); fetch_affine(b,kb); fetch_affine(c,kc);
        for(int ch=0;ch<b.c;ch+=8) {
            Word taps[9]={};
#pragma HLS ARRAY_PARTITION variable=taps complete
            for(int p=0;p<8;p++)
                for(int tap=0;tap<9;tap++) {
#pragma HLS PIPELINE II=1
                    taps[tap]|=Word(uint8_t(weights[b.weights+(ch+p)*9+tap]))<<(8*p);
                }
            for(int tap=0;tap<9;tap++) {
#pragma HLS PIPELINE II=1
                dw[(ch/8)%2][(ch/16)*9+tap]=taps[tap];
            }
        }
        const int src=block==10?20000:0, dst=block==9?20000:0;
        int next_row=0;
        for(int y=0;y<b.oh;y++) {
            for(;next_row<a.h && next_row<=b.stride*y+1;next_row++) {
                for(int x=0;x<a.w;x++) {
                    int pos=(next_row*a.w+x)*a.c;
                    for(int ic=0;ic<a.c;ic++) {
#pragma HLS PIPELINE II=1
                        pixel[ic]=block==0?input[pos+ic]:encode(feature[src+pos+ic],layer[base-1]);
                    }
                    matrix_pixel(pixel,bank,0,a.c,a.oc,result);
                    for(int ch=0;ch<a.oc;ch+=8) {
#pragma HLS PIPELINE II=1
                        Word word=0;
                        for(int k=0;k<8;k++) {
#pragma HLS UNROLL
                            word|=Word(uint8_t(act(a,ka[ch+k],result[ch+k])))<<(8*k);
                        }
                        ring[(ch/8)%2][(next_row%3)*288+x*(a.oc/16)+ch/16]=word;
                    }
                }
            }
            for(int x=0;x<b.ow;x++) {
                int acc[16];
#pragma HLS ARRAY_PARTITION variable=acc complete
                int ch=0,tap=0;
                for(int i=0;i<(b.c/16)*9;i++) {
#pragma HLS PIPELINE II=1
                    int iy=y*b.stride+tap/3-1,ix=x*b.stride+tap%3-1;
                    int addr=(iy%3)*288+ix*(b.c/16)+ch/16;
                    bool inside=iy>=0 && iy<b.h && ix>=0 && ix<b.w;
                    Word lo=inside?ring[0][addr]:0,hi=inside?ring[1][addr]:0;
                    Word wlo=dw[0][i],whi=dw[1][i];
                    for(int p=0;p<16;p++) {
#pragma HLS UNROLL
                        int16_t prod=byte((p<8?lo:hi)>>(8*(p%8)))*byte((p<8?wlo:whi)>>(8*(p%8)));
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
                        int sum=(tap==0?0:acc[p])+prod;
                        acc[p]=sum;
                        if(tap==8) result[ch+p]=sum;
                    }
                    if(++tap==9) {tap=0;ch+=16;}
                }
                for(int i=0;i<b.oc;i+=8) {
#pragma HLS PIPELINE II=1
                    for(int k=0;k<8;k++) {
#pragma HLS UNROLL
                        pixel[i+k]=act(b,kb[i+k],result[i+k]);
                    }
                }
                matrix_pixel(pixel,bank,offset,c.c,c.oc,result);
                for(int oc=0;oc<c.oc;oc++) {
#pragma HLS PIPELINE II=1
                    // Each iteration updates a different channel; on a skip the old
                    // value of that same channel is consumed before writing it.
#pragma HLS DEPENDENCE variable=feature inter false
                    int pos=(y*c.w+x)*c.oc+oc;
                    wide fixed=rounded<18>(wide(result[oc])*kc[oc].k+kc[oc].bias);
                    if(c.skip) fixed+=feature[src+pos];
                    if(block==15) output[pos]=encode(fixed,c);
                    else feature[dst+pos]=fixed;
                }
            }
        }
    }
}
