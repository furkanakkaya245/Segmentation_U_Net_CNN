import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import warnings
warnings.filterwarnings("ignore")
def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)
class conv_block(nn.Module):
    def __init__(self, in_c, out_c, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout) if dropout>0 else nn.Identity()
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        return x

# -----------------------------
# Attention Block
# -----------------------------
class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

# -----------------------------
# Attention U-Net++ (Daha Derin)
# -----------------------------
class AttentionUNetPP(nn.Module):
    def __init__(self, in_c=3, out_c=1, base_ch=64, dropout=0.1):
        super().__init__()
        # Encoder
        self.e1 = conv_block(in_c, base_ch)
        self.e2 = conv_block(base_ch, base_ch*2)
        self.e3 = conv_block(base_ch*2, base_ch*4, dropout=0.1)
        self.e4 = conv_block(base_ch*4, base_ch*8, dropout=0.2)
        self.e5 = conv_block(base_ch*8, base_ch*16, dropout=0.3)
        self.b  = conv_block(base_ch*16, base_ch*32, dropout=0.4)
        self.pool = nn.MaxPool2d(2)

        # Upsample layers
        self.up5to4 = nn.ConvTranspose2d(base_ch*32, base_ch*16, 2, stride=2)
        self.up4to3 = nn.ConvTranspose2d(base_ch*16, base_ch*8, 2, stride=2)
        self.up3to2 = nn.ConvTranspose2d(base_ch*8, base_ch*4, 2, stride=2)
        self.up2to1 = nn.ConvTranspose2d(base_ch*4, base_ch*2, 2, stride=2)
        self.up1to0 = nn.ConvTranspose2d(base_ch*2, base_ch, 2, stride=2)

        # Attention blocks
        self.att4 = AttentionBlock(F_g=base_ch*16, F_l=base_ch*16, F_int=base_ch*8)
        self.att3 = AttentionBlock(F_g=base_ch*8, F_l=base_ch*8, F_int=base_ch*4)
        self.att2 = AttentionBlock(F_g=base_ch*4, F_l=base_ch*4, F_int=base_ch*2)
        self.att1 = AttentionBlock(F_g=base_ch*2, F_l=base_ch*2, F_int=base_ch)

        # Decoder
        self.d4 = conv_block(base_ch*16 + base_ch*16, base_ch*16, dropout)
        self.d3 = conv_block(base_ch*8 + base_ch*8, base_ch*8, dropout)
        self.d2 = conv_block(base_ch*4 + base_ch*4, base_ch*4, dropout)
        self.d1 = conv_block(base_ch*2 + base_ch*2, base_ch*2, dropout)
        self.d0 = conv_block(base_ch + base_ch, base_ch, dropout)

        self.output = nn.Conv2d(base_ch, out_c, 1)

    @staticmethod
    def _cat_resize(a, b):
        if a.shape[-2:] != b.shape[-2:]:
            b = F.interpolate(b, size=a.shape[-2:], mode='bilinear', align_corners=False)
        return torch.cat([a, b], dim=1)

    def forward(self, x):
        # Encoder
        e1 = self.e1(x); p1 = self.pool(e1)
        e2 = self.e2(p1); p2 = self.pool(e2)
        e3 = self.e3(p2); p3 = self.pool(e3)
        e4 = self.e4(p3); p4 = self.pool(e4)
        e5 = self.e5(p4); p5 = self.pool(e5)
        b  = self.b(p5)

        # Decoder with attention
        d4 = self.d4(self._cat_resize(self.up5to4(b), self.att4(self.up5to4(b), e5)))
        d3 = self.d3(self._cat_resize(self.up4to3(d4), self.att3(self.up4to3(d4), e4)))
        d2 = self.d2(self._cat_resize(self.up3to2(d3), self.att2(self.up3to2(d3), e3)))
        d1 = self.d1(self._cat_resize(self.up2to1(d2), self.att1(self.up2to1(d2), e2)))
        d0 = self.d0(self._cat_resize(self.up1to0(d1), e1))

        return self.output(d0)