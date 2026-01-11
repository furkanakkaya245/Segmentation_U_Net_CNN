import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from model import u_net_built
from veri_yukleme import veriYukle

# -----------------------------
# Hyperparametreler
# -----------------------------
batch_size = 2        # Küçültüldü, GPU/CPU yavaşsa sorun çıkmasın
lr = 1e-4
num_epochs = 20
patch_size = 256      # Küçültüldü
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Dataset ve DataLoader
# -----------------------------
train_dataset = veriYukle(
    "D://derinOgrenme//tiff//train",
    "D://derinOgrenme//tiff//train_labels",
    augment=True,
    patch_size=patch_size
)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

val_dataset = veriYukle(
    "D://derinOgrenme//tiff//val",
    "D://derinOgrenme//tiff//val_labels",
    augment=False,
    patch_size=patch_size
)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# -----------------------------
# Dataset kontrolu
# -----------------------------
print("Train dataset boyutu:", len(train_dataset))
print("Val dataset boyutu:", len(val_dataset))

images, masks = next(iter(train_loader))
print("İlk batch shapes:", images.shape, masks.shape)

# -----------------------------
# Model, loss, optimizer
# -----------------------------
model = u_net_built().to(device)
criterion = nn.BCEWithLogitsLoss()  # Binary segmentation için uygun
optimizer = optim.Adam(model.parameters(), lr=lr)

# IoU metric fonksiyonu
def iou_score(preds, masks, threshold=0.5):
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()
    intersection = (preds * masks).sum(dim=(1,2,3))
    union = ((preds + masks) > 0).float().sum(dim=(1,2,3))
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.mean().item()

# -----------------------------
# Eğitim döngüsü
# -----------------------------
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    running_iou = 0.0
    for i, (images, masks) in enumerate(train_loader):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        running_iou += iou_score(outputs, masks) * images.size(0)

        # Her batch sonrası print
        print(f"Epoch [{epoch+1}/{num_epochs}] Batch [{i+1}/{len(train_loader)}] Loss: {loss.item():.4f}")

    epoch_loss = running_loss / len(train_dataset)
    epoch_iou = running_iou / len(train_dataset)
    print(f"Epoch [{epoch+1}/{num_epochs}]  Loss: {epoch_loss:.4f}  IoU: {epoch_iou:.4f}")

# -----------------------------
# Model kaydetme
# -----------------------------
torch.save(model.state_dict(), "u_net_massachusetts.pth")
print("Model ağirliklari kaydedildi.")
