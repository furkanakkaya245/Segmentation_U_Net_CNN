import torch
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import albumentations as A
from albumentations.pytorch import ToTensorV2
import pennylane as qml
import torch.nn as nn

# -----------------------------
# Dataset
# -----------------------------
class MassachusettsDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.images = sorted(os.listdir(image_dir))
        self.masks = sorted(os.listdir(mask_dir))
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = mask / 255.0  # normalize 0-1

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            mask = mask.unsqueeze(0)  # (1,H,W)

        return image.float(), mask.float()

# -----------------------------
# Augmentation
# -----------------------------
def get_transforms():
    return A.Compose([
        A.Resize(128, 128),
        ToTensorV2()
    ])

# -----------------------------
# Quantum Layer
# -----------------------------
n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)
    for i in range(n_qubits):
        qml.RZ(weights[i], wires=i)
    for i in range(n_qubits-1):
        qml.CNOT(wires=[i, i+1])
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

weight_shapes = {"weights": n_qubits}
qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)

# -----------------------------
# U-Net + Quantum
# -----------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class UNetQuantum(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBlock(3, 16)
        self.pool = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(16, 32)
        self.bottleneck = ConvBlock(32, n_qubits)
        self.qlayer = qlayer
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec1 = ConvBlock(n_qubits, 16)
        self.out_conv = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        b, _, h, w = x.shape
        x1 = self.enc1(x)
        x2 = self.pool(x1)
        x3 = self.enc2(x2)
        x4 = self.pool(x3)

        # Bottleneck
        x_bottleneck = self.bottleneck(x4)
        x_flat = x_bottleneck.mean(dim=(2,3))  # (batch, n_qubits)
        x_quantum_list = []
        for i in range(b):
            q_out = self.qlayer(x_flat[i].detach())
            x_quantum_list.append(q_out)
        x_quantum = torch.stack(x_quantum_list, dim=0)  # (batch, n_qubits)
        x_quantum = x_quantum.unsqueeze(-1).unsqueeze(-1)  # (batch, n_qubits, 1, 1)
        x_up = self.up(x_quantum)

        # Decoder
        x_dec = self.dec1(x_up)
        out = torch.sigmoid(self.out_conv(x_dec))
        return out

# -----------------------------
# Dataset ve DataLoader
# -----------------------------
image_dir = "D://derinOgrenme//tiff//test"
mask_dir = "D://derinOgrenme//tiff//test_labels"
dataset = MassachusettsDataset(image_dir, mask_dir, transform=get_transforms())
loader = DataLoader(dataset, batch_size=2, shuffle=False)

# -----------------------------
# Model Yükleme
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNetQuantum().to(device)
model.load_state_dict(torch.load("D://derinOgrenme//quantum_unet_model.pth", map_location=device))
model.eval()

# -----------------------------
# IoU Hesaplama
# -----------------------------
def iou_score(preds, masks, threshold=0.5):
    preds = (preds > threshold).float()
    intersection = (preds * masks).sum(dim=(1,2,3))
    union = ((preds + masks) > 0).float().sum(dim=(1,2,3))
    return ((intersection + 1e-6) / (union + 1e-6)).mean().item()



# -----------------------------
# Tahmin ve Görselleştirme
# -----------------------------
total_iou = 0
with torch.no_grad():
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        outputs = model(images)

        # Maskenin boyutuna göre resize
        outputs = torch.nn.functional.interpolate(outputs, size=masks.shape[2:], mode='bilinear', align_corners=True)

        preds = (outputs > 0.5).float()

        total_iou += iou_score(outputs, masks) * images.size(0)

        img = images[0].cpu().permute(1,2,0).numpy()
        img = np.clip(img, 0, 1)
        pred_mask = preds[0].cpu().squeeze().numpy()
        mask = masks[0].cpu().squeeze().numpy()

        # Overlay
        overlay = img.copy()
        overlay[pred_mask==1] = [1,0,0]  # kırmızı
        blended = img * 0.5 + overlay * 0.5

        plt.figure(figsize=(12,4))
        plt.subplot(1,3,1)
        plt.title("Original Image")
        plt.imshow(img)
        plt.axis('off')
        plt.subplot(1,3,2)
        plt.title("Prediction Overlay")
        plt.imshow(blended)
        plt.axis('off')
        plt.subplot(1,3,3)
        plt.title("Ground Truth Mask")
        plt.imshow(mask, cmap='gray')
        plt.axis('off')
        plt.show()
        break  # Sadece ilk batch

val_iou = total_iou / len(dataset)
print("Validation IoU:", val_iou)

