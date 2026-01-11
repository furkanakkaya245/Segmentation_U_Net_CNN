import torch
from torch.utils.data import DataLoader
from model import u_net_built
from veri_yukleme import veriYukle
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Hyperparametreler
# -----------------------------
patch_size = 256
batch_size = 2
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Dataset ve DataLoader
# -----------------------------
val_dataset = veriYukle(
    "D://derinOgrenme//tiff//test",
    "D://derinOgrenme//tiff//test_labels",
    augment=False,
    patch_size=patch_size
)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# -----------------------------
# Model yükleme
# -----------------------------
model = u_net_built().to(device)
model.load_state_dict(torch.load("D://derinOgrenme//best_model.pth", map_location=device))
model.eval()

# -----------------------------
# IoU metric
# -----------------------------
def iou_score(preds, masks, threshold=0.5):
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()
    intersection = (preds * masks).sum(dim=(1,2,3))
    union = ((preds + masks) > 0).float().sum(dim=(1,2,3))
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.mean().item()

# -----------------------------
# Tahmin ve görselleştirme (kırmızı overlay)
# -----------------------------
total_iou = 0
with torch.no_grad():
    for images, masks in val_loader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        preds = torch.sigmoid(outputs)
        preds = (preds > 0.5).float()

        # IoU hesapla
        total_iou += iou_score(outputs, masks) * images.size(0)

        # İlk batch için görselleştir
        img = images[0].cpu().permute(1,2,0).numpy()
        img = (img * np.array([0.229,0.224,0.225]) + np.array([0.485,0.456,0.406]))  # normalize geri al
        img = np.clip(img, 0, 1)

        mask = masks[0].cpu().squeeze().numpy()
        pred = preds[0].cpu().squeeze().numpy()

        # Overlay oluştur
        overlay = img.copy()
        overlay[pred==1] = [1,0,0]  # kırmızı renk

        alpha = 0.5
        blended = img*(1-alpha) + overlay*alpha

        plt.figure(figsize=(12,4))
        plt.subplot(1,3,1)
        plt.title("Image")
        plt.imshow(img)
        plt.axis('off')

        plt.subplot(1,3,2)
        plt.title("Prediction Overlay")
        plt.imshow(blended)
        plt.axis('off')

        plt.subplot(1,3,3)
        plt.title("Ground Truth")
        plt.imshow(mask, cmap='gray')
        plt.axis('off')

        

        plt.show()
        break  # sadece ilk batch

val_iou = total_iou / len(val_dataset)
print("Validation IoU:", val_iou)
