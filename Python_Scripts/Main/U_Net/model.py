import torch
import torch.nn as nn
import convolution_block as cb
class u_net_built(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1=cb.encoder_block(3,64)
        self.e2=cb.encoder_block(64,128)
        self.e3=cb.encoder_block(128,256)
        self.e4=cb.encoder_block(256,512)

        self.b=cb.conv_block(512, 1024)

        self.d1=cb.decoder_block(1024,512)
        self.d2=cb.decoder_block(512,256)
        self.d3=cb.decoder_block(256,128)
        self.d4=cb.decoder_block(128,64)

        self.output= nn.Conv2d(64, 1, kernel_size=1) # binary segmentation

    def forward(self, inputs):
        s1, p1= self.e1(inputs)
        s2, p2= self.e2(p1)
        s3, p3= self.e3(p2)
        s4, p4= self.e4(p3)

        b=self.b(p4)

        d1= self.d1(b, s4)
        d2= self.d2(d1, s3)
        d3= self.d3(d2, s2)
        d4= self.d4(d3, s1)

        outputs= self.output(d4)
        return outputs
print("U-Net Basari ile Olusturuldu...")

