# unet_massachusetts_clean.py

import os
import numpy as np
import cv2
from glob import glob
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

# -----------------------
# Dataset Sınıfı
# -----------------------
class MassachusettsDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        exts = ['*.tif', '*.tiff', '*.png', '*.jpg', '*.jpeg']
        self.image_paths = []
        self.mask_paths = []
        for ext in exts:
            self.image_paths.extend(glob(os.path.join(image_dir, ext)))
            self.mask_paths.extend(glob(os.path.join(mask_dir, ext)))

        self.image_paths = sorted(self.image_paths)
        self.mask_paths = sorted(self.mask_paths)

        if len(self.image_paths) == 0 or len(self.mask_paths) == 0:
            raise ValueError(f"No images or masks found. Check paths:\n{image_dir}\n{mask_dir}")
        if len(self.image_paths) != len(self.mask_paths):
            raise ValueError(f"Number of images ({len(self.image_paths)}) and masks ({len(self.mask_paths)}) do not match.")

        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        mask = mask / 255.0
        mask = mask.astype(np.float32)
        mask = np.expand_dims(mask, axis=-1)  # HWC [H,W,1]

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        # Albumentations sonrası maskeyi channel-first yap
        if mask.ndim == 3 and mask.shape[0] != 1:
            mask = mask.permute(2,0,1)  # HWC -> CHW

        return image, mask

# -----------------------
# Augmentasyonlar
# -----------------------
IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256

train_transform = A.Compose([
    A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2()
], is_check_shapes=False)  # Hata almamak için shapes check kapalı

val_transform = A.Compose([
    A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2()
], is_check_shapes=False)

# -----------------------
# U-Net Mimarisi
# -----------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_classes=1):
        super(UNet, self).__init__()
        self.dconv_down1 = DoubleConv(3, 64)
        self.dconv_down2 = DoubleConv(64, 128)
        self.dconv_down3 = DoubleConv(128, 256)
        self.dconv_down4 = DoubleConv(256, 512)

        self.maxpool = nn.MaxPool2d(2)
        self.upsample4 = nn.ConvTranspose2d(512, 512, 2, stride=2)
        self.dconv_up3 = DoubleConv(512+256, 256)
        self.dconv_up2 = DoubleConv(256+128, 128)
        self.dconv_up1 = DoubleConv(128+64, 64)

        self.conv_last = nn.Conv2d(64, n_classes, 1)

    def forward(self, x):
        conv1 = self.dconv_down1(x)
        x = self.maxpool(conv1)

        conv2 = self.dconv_down2(x)
        x = self.maxpool(conv2)

        conv3 = self.dconv_down3(x)
        x = self.maxpool(conv3)

        conv4 = self.dconv_down4(x)
        x = self.upsample4(conv4)
        x = torch.cat([x, conv3], dim=1)
        x = self.dconv_up3(x)
        x = nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)

        x = torch.cat([x, conv2], dim=1)
        x = self.dconv_up2(x)
        x = nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)

        x = torch.cat([x, conv1], dim=1)
        x = self.dconv_up1(x)
        out = self.conv_last(x)
        out = torch.sigmoid(out)
        return out

# -----------------------
# Eğitim Fonksiyonu
# -----------------------
def train_model(model, train_loader, val_loader, device, epochs=50, lr=1e-3, save_path="unet_model.pth"):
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
            print(f"Model kaydedildi: {save_path}")

# -----------------------
# Main
# -----------------------
if __name__ == "__main__":
    train_image_dir = r"D:\derinOgrenme\tiff\train"
    train_mask_dir = r"D:\derinOgrenme\tiff\train_labels"
    val_image_dir = r"D:\derinOgrenme\tiff\val"
    val_mask_dir = r"D:\derinOgrenme\tiff\val_labels"

    train_dataset = MassachusettsDataset(train_image_dir, train_mask_dir, transform=train_transform)
    val_dataset = MassachusettsDataset(val_image_dir, val_mask_dir, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(n_classes=1).to(device)

    train_model(model, train_loader, val_loader, device, epochs=50, lr=1e-3)
