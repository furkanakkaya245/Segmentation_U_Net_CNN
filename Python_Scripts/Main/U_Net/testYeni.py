# -----------------------------
# test_model.py
# -----------------------------

import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import cv2
from unet_residual_attention import ResidualAttentionUNet, MassachusettsDataset, val_transform

# -----------------------------
# Hyperparametreler
# -----------------------------
patch_size = 256
batch_size = 2
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Dataset ve DataLoader
# -----------------------------
val_image_dir = "D://Semiautomatic_Bulding_Segmentation//Data//01_True_Ortophoto//tiff//test"
val_mask_dir = "D://Semiautomatic_Bulding_Segmentation//Data//01_True_Ortophoto//tiff//test_labels"

val_dataset = MassachusettsDataset(val_image_dir, val_mask_dir, transform=val_transform)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# -----------------------------
# Model yükleme
# -----------------------------
model = ResidualAttentionUNet(n_classes=1).to(device)
model.load_state_dict(torch.load("D://Semiautomatic_Bulding_Segmentation//Models//best_model1_0.pth", map_location=device))
model.eval()

# -----------------------------
# IoU ve Loss hesaplama
# -----------------------------
criterion = torch.nn.BCELoss()

all_iou = []
all_loss = []

max_display = 10
count = 0

with torch.no_grad():
    for images, masks in val_loader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        loss = criterion(outputs, masks)

        # IoU hesaplama
        preds = (outputs > 0.5).float()
        intersection = (preds * masks).sum(dim=(1,2,3))
        union = ((preds + masks) > 0).float().sum(dim=(1,2,3))
        iou = (intersection + 1e-6) / (union + 1e-6)

        all_loss.extend([loss.item()] * images.size(0))
        all_iou.extend(iou.cpu().numpy())

        # Görselleştirme
        for i in range(images.size(0)):
            img_tensor = images[i].cpu()
            # Normalize edilmiş ise tersine çevir
            img = img_tensor.permute(1,2,0).numpy()
            img = img * np.array([0.229,0.224,0.225]) + np.array([0.485,0.456,0.406])
            img = np.clip(img, 0, 1)

            mask = masks[i].cpu().squeeze().numpy()
            pred = preds[i].cpu().squeeze().numpy()

            plt.figure(figsize=(12,4))
            plt.subplot(1,3,1)
            plt.title("Original Image")
            plt.imshow(img)
            plt.axis('off')

            plt.subplot(1,3,2)
            plt.title("Ground Truth Mask")
            plt.imshow(mask, cmap='gray')
            plt.axis('off')

            plt.subplot(1,3,3)
            plt.title("Predicted Mask")
            plt.imshow(pred, cmap='gray')
            plt.axis('off')

            plt.show()

            count += 1
            if count >= max_display:
                break
        if count >= max_display:
            break

# -----------------------------
# Analiz Grafikleri
# -----------------------------
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(all_loss, label="Loss")
plt.xlabel("Sample")
plt.ylabel("Loss")
plt.title("Test Loss per Sample")
plt.legend()

plt.subplot(1,2,2)
plt.plot(all_iou, label="IoU", color='green')
plt.xlabel("Sample")
plt.ylabel("IoU")
plt.title("Test IoU per Sample")
plt.legend()

plt.show()

print(f"Average Test Loss: {np.mean(all_loss):.4f}")
print(f"Average Test IoU: {np.mean(all_iou):.4f}")
