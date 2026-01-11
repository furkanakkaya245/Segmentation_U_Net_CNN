import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Eski: from model import u_net_built
# Yeni:
from model_att_unet import AttUNet
from losses import BCEDiceLoss

from veri_yukleme import veriYukle

batch_size = 2
lr = 1e-4
num_epochs = 5
patch_size = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_dataset = veriYukle("D://derinOgrenme//tiff//train",
                          "D://derinOgrenme//tiff//train_labels",
                          augment=True, patch_size=patch_size)
val_dataset   = veriYukle("D://derinOgrenme//tiff//val",
                          "D://derinOgrenme//tiff//val_labels",
                          augment=False, patch_size=patch_size)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

print("Train:", len(train_dataset), "Val:", len(val_dataset))

# --- MODEL + LOSS + OPT ---
model = AttUNet(in_channels=3, out_channels=1, base_c=32).to(device)
criterion = BCEDiceLoss(bce_weight=0.5)   # BCE + Dice
optimizer = optim.Adam(model.parameters(), lr=lr)

def iou_score(logits, masks, th=0.5):
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        preds = (probs > th).float()
        inter = (preds * masks).sum(dim=(1,2,3))
        union = ((preds + masks) > 0).float().sum(dim=(1,2,3))
        iou   = (inter + 1e-6) / (union + 1e-6)
        return iou.mean().item()

best_val_iou = 0.0
for epoch in range(num_epochs):
    # ---- TRAIN ----
    model.train()
    tr_loss, tr_iou = 0.0, 0.0
    for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        tr_loss += loss.item() * images.size(0)
        tr_iou  += iou_score(outputs, masks) * images.size(0)

    tr_loss /= len(train_dataset)
    tr_iou  /= len(train_dataset)

    # ---- VALID ----
    model.eval()
    val_loss, val_iou = 0.0, 0.0
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = criterion(outputs, masks)
            val_loss += loss.item() * images.size(0)
            val_iou  += iou_score(outputs, masks) * images.size(0)

    val_loss /= len(val_dataset)
    val_iou  /= len(val_dataset)

    print(f"Epoch [{epoch+1}/{num_epochs}] "
          f"TrainLoss: {tr_loss:.4f} | TrainIoU: {tr_iou:.4f} "
          f"ValLoss: {val_loss:.4f} | ValIoU: {val_iou:.4f}")

    # Basit model kaydetme (en iyi Val IoU)
    if val_iou > best_val_iou:
        best_val_iou = val_iou
        torch.save(model.state_dict(), "att_unet_best.pth")
        print(">> En iyi model güncellendi (IoU: {:.4f})".format(best_val_iou))
