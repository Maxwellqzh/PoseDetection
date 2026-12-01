import torch.nn as nn


class DCBR(nn.Module):
    def __init__(self,inp,stride=1):
        super(DCBR, self).__init__()
        self.features =  nn.Sequential(
        nn.Conv2d(inp,inp,3,stride,1,bias=False,groups=inp),
        nn.BatchNorm2d(inp),
        nn.ReLU6(inplace=True))

    def forward(self,x):
        return self.features(x)


class DTBR(nn.Module):
    def __init__(self,inp,stride=2):
        super(DTBR, self).__init__()
        self.features =  nn.Sequential(
        nn.ConvTranspose2d(inp,inp,3,stride,1,output_padding=1,bias=False,groups=inp),
        nn.BatchNorm2d(inp),
        nn.ReLU6(inplace=True)
        )
    def forward(self,x):
        return self.features(x)


class PCBR(nn.Module):
    def __init__(self,inp,oup):
        super(PCBR, self).__init__()
        self.features =  nn.Sequential(
            nn.Conv2d(inp,oup,1,1,0,bias=False),
            nn.BatchNorm2d(oup),
            nn.ReLU6(inplace=True),
        )
    def forward(self,x):
        return self.features(x)


class PCB(nn.Module):
    def __init__(self,inp,oup):
        super(PCB, self).__init__()
        self.features = nn.Sequential(
        nn.Conv2d(inp,oup,1,1,0,bias=False),
        nn.BatchNorm2d(oup),
    )
    def forward(self,x):
        return self.features(x)


class LB(nn.Module):
    def __init__(self,inp,oup,expand_ratio=6,stride=1,shortcut=True):
        super(LB, self).__init__()
        self.seq= nn.Sequential(
            PCBR(inp,expand_ratio*inp),
            DCBR(inp*expand_ratio,stride),
            PCB(inp*expand_ratio,oup)
        )
        self.shortcut=shortcut
    def forward(self,x):
        out=self.seq(x)
        if self.shortcut:
            out+=x
        return out


class HeatmapHead(nn.Module):
    def __init__(self,inp,dec_size = 128,fused = True):
        super().__init__()
        self.fused = fused
        self.inp = inp
        self.features = nn.Sequential(
            PCBR(inp,dec_size),        #8*6*128
            DTBR(dec_size),              #16*12*128
            PCBR(dec_size,dec_size),         
            DTBR(dec_size),              #32*24*128
            PCBR(dec_size,dec_size),        
            DTBR(dec_size),              #64*48*128
            PCBR(dec_size,dec_size),        
            nn.Conv2d(dec_size,17,1,1,0,bias=False) 
        )

    def forward(self,x):
        x = self.features(x)
        return x
