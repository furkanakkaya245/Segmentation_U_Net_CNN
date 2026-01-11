# ----------------------------
# unet_residual_attention_colab.py
# ----------------------------

import os
import numpy as np
import cv2
from glob import glob
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

# ----------------------------
# Dataset
# ----------------------------
IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256

class MassachusettsDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        exts = ['*.tif', '*.tiff', '*.png', '*.jpg', '*.jpeg']
        self.image_paths, self.mask_paths = [], []

        for ext in exts:
            self.image_paths.extend(glob(os.path.join(image_dir, ext)))
            self.mask_paths.extend(glob(os.path.join(mask_dir, ext)))

        self.image_paths = sorted(self.image_paths)
        self.mask_paths = sorted(self.mask_paths)

        if len(self.image_paths) == 0 or len(self.mask_paths) == 0:
            raise ValueError(f"No images or masks found.\n{image_dir}\n{mask_dir}")
        if len(self.image_paths) != len(self.mask_paths):
            raise ValueError(f"Images ({len(self.image_paths)}) and masks ({len(self.mask_paths)}) do not match.")

        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT))

        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (IMAGE_WIDTH, IMAGE_HEIGHT))
        mask = mask / 255.0
        mask = mask.astype(np.float32)
        mask = np.expand_dims(mask, axis=0)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        return image, mask

# ----------------------------
# Augmentasyonlar
# ----------------------------
train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2()
], is_check_shapes=False)

val_transform = A.Compose([
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2()
], is_check_shapes=False)

# ----------------------------
# Residual Block
# ----------------------------
class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch)
        )
        self.relu = nn.ReLU(inplace=True)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return self.relu(self.conv(x) + self.skip(x))

# ----------------------------
# Attention Block
# ----------------------------
class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, stride=1, padding=0, bias=True),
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

# ----------------------------
# Residual Attention UNet
# ----------------------------
class ResidualAttentionUNet(nn.Module):
    def __init__(self, n_classes=1):
        super().__init__()
        self.pool = nn.MaxPool2d(2)

        self.enc1 = ResidualBlock(3,64)
        self.enc2 = ResidualBlock(64,128)
        self.enc3 = ResidualBlock(128,256)
        self.enc4 = ResidualBlock(256,512)

        self.up4 = nn.ConvTranspose2d(512,512,2,stride=2)
        self.att4 = AttentionBlock(F_g=512,F_l=256,F_int=256)
        self.dec4 = ResidualBlock(512+256,256)

        self.up3 = nn.ConvTranspose2d(256,256,2,stride=2)
        self.att3 = AttentionBlock(F_g=256,F_l=128,F_int=128)
        self.dec3 = ResidualBlock(256+128,128)

        self.up2 = nn.ConvTranspose2d(128,128,2,stride=2)
        self.att2 = AttentionBlock(F_g=128,F_l=64,F_int=64)
        self.dec2 = ResidualBlock(128+64,64)

        self.conv_last = nn.Conv2d(64,n_classes,1)

    def forward(self,x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Decoder
        d4 = self.up4(e4)
        e3 = self.att4(d4, e3)
        d4 = torch.cat([d4,e3],dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        e2 = self.att3(d3, e2)
        d3 = torch.cat([d3,e2],dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        e1 = self.att2(d2, e1)
        d2 = torch.cat([d2,e1],dim=1)
        d2 = self.dec2(d2)

        out = self.conv_last(d2)
        out = torch.sigmoid(out)
        return out

# ----------------------------
# Eğitim Fonksiyonu
# ----------------------------
def train_model(model, train_loader, val_loader, device, epochs=50, lr=1e-3, save_path="/content/drive/MyDrive/derinOgrenme/best_model1_0.pth"):
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_val_loss = np.inf

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for images, masks in tqdm(train_loader):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_loss:.4f} Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f"Best model saved: {save_path}")
