import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------
# Temel Conv Bloğu
# ---------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_c)
        self.relu  = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x

# ---------------------------
# Attention Gate
# (Oktay et al., Attention U-Net)
# ---------------------------
class AttentionGate(nn.Module):
    def __init__(self, in_c_skip, in_c_gate, inter_c):
        super().__init__()
        # Skip ve gate sinyalini aynı ara kanala projekte et
        self.theta = nn.Conv2d(in_c_skip, inter_c, kernel_size=2, stride=2, bias=False)
        self.phi   = nn.Conv2d(in_c_gate, inter_c, kernel_size=1, bias=False)
        self.psi   = nn.Conv2d(inter_c, 1, kernel_size=1, bias=True)
        self.bn    = nn.BatchNorm2d(inter_c)
        self.relu  = nn.ReLU(inplace=True)
        self.sig   = nn.Sigmoid()

    def forward(self, x_skip, x_gate):
        # x_skip: encoder'dan gelen (yüksek çöz.), x_gate: decoder'daki alçak çöz. "gating" sinyali
        theta_x = self.theta(x_skip)             # downsample skip
        phi_g   = self.phi(x_gate)
        attn    = self.relu(self.bn(theta_x + phi_g))
        attn    = self.sig(self.psi(attn))
        # attn upsample, skip ile aynı boyuta getir
        attn    = F.interpolate(attn, size=x_skip.shape[2:], mode="bilinear", align_corners=True)
        # skip'i ağırlıkla
        out     = x_skip * attn
        return out

# ---------------------------
# Up + Conv Bloğu (TransposeConv yerine)
# ---------------------------
class UpBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up     = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.reduce = nn.Conv2d(in_c, out_c, kernel_size=1, bias=False)
        self.conv   = ConvBlock(out_c*2, out_c)

    def forward(self, x, skip):
        x = self.up(x)
        x = self.reduce(x)           # kanal sayısını out_c’ye indir
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x

# ---------------------------
# Attention U-Net
# ---------------------------
class AttUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base_c=64):
        super().__init__()
        # Encoder
        self.e1 = ConvBlock(in_channels, base_c)
        self.p1 = nn.MaxPool2d(2)

        self.e2 = ConvBlock(base_c, base_c*2)
        self.p2 = nn.MaxPool2d(2)

        self.e3 = ConvBlock(base_c*2, base_c*4)
        self.p3 = nn.MaxPool2d(2)

        self.e4 = ConvBlock(base_c*4, base_c*8)
        self.p4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ConvBlock(base_c*8, base_c*16)

        # Attention Gates (skip’leri kapıda süzer)
        self.g1 = AttentionGate(in_c_skip=base_c*8,  in_c_gate=base_c*16, inter_c=base_c*8)
        self.g2 = AttentionGate(in_c_skip=base_c*4,  in_c_gate=base_c*8,  inter_c=base_c*4)
        self.g3 = AttentionGate(in_c_skip=base_c*2,  in_c_gate=base_c*4,  inter_c=base_c*2)
        self.g4 = AttentionGate(in_c_skip=base_c,    in_c_gate=base_c*2,  inter_c=base_c)

        # Decoder (bilinear upsample + conv)
        self.d1 = UpBlock(base_c*16, base_c*8)
        self.d2 = UpBlock(base_c*8,  base_c*4)
        self.d3 = UpBlock(base_c*4,  base_c*2)
        self.d4 = UpBlock(base_c*2,  base_c)

        self.out_conv = nn.Conv2d(base_c, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        s1 = self.e1(x); p1 = self.p1(s1)
        s2 = self.e2(p1); p2 = self.p2(s2)
        s3 = self.e3(p2); p3 = self.p3(s3)
        s4 = self.e4(p3); p4 = self.p4(s4)

        b  = self.bottleneck(p4)

        # Gating + Attention’lı skip’ler
        a4 = self.g1(s4, b)
        x  = self.d1(b, a4)

        a3 = self.g2(s3, x)
        x  = self.d2(x, a3)

        a2 = self.g3(s2, x)
        x  = self.d3(x, a2)

        a1 = self.g4(s1, x)
        x  = self.d4(x, a1)

        out = self.out_conv(x)  # logits
        return out
