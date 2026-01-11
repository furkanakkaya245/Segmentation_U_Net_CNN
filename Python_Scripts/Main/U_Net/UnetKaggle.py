# train_unet_buildings.py
import os, sys, math, argparse, time, json, random
from glob import glob
import numpy as np
import cv2
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

# -----------------------------
# Utils
# -----------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p

# -----------------------------
# Dataset
# -----------------------------
class PairDataset(Dataset):
    """
    Images and masks must share the SAME filename (e.g., 123.png in both folders).
    Mask is binary or will be binarized (>=128 -> 1).
    """
    def __init__(self, img_dir, msk_dir, transform=None, threshold=128):
        self.img_paths = sorted([p for p in glob(os.path.join(img_dir, "*")) if not os.path.basename(p).startswith(".")])
        self.msk_dir = msk_dir
        self.transform = transform
        self.threshold = threshold

        # check masks exist
        missing = []
        for p in self.img_paths:
            name = os.path.basename(p)
            mp = os.path.join(msk_dir, name)
            if not os.path.exists(mp):
                missing.append(name)
        if missing:
            raise FileNotFoundError(
                f"Mask files not found for {len(missing)} images. "
                f"Example missing: {missing[:5]}"
            )

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        ip = self.img_paths[idx]
        name = os.path.basename(ip)
        mp = os.path.join(self.msk_dir, name)

        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read image: {ip}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Failed to read mask: {mp}")
        mask = (mask >= self.threshold).astype(np.float32)  # (H,W), {0,1}

        if self.transform is not None:
            aug = self.transform(image=img, mask=mask)
            img, mask = aug["image"], aug["mask"]

        # to CHW tensors
        # img already tensor from ToTensorV2
        mask = mask[None, ...]  # (1,H,W)
        return img, mask

# -----------------------------
# Albumentations pipelines
# -----------------------------
def build_transforms(img_size: int):
    train_tf = A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomRotate90(p=0.2),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=20,
                           border_mode=cv2.BORDER_REFLECT_101, p=0.3),
        A.RandomBrightnessContrast(p=0.2),
        A.GaussNoise(p=0.1),
        A.Normalize(mean=(0.0,0.0,0.0), std=(1.0,1.0,1.0)),
        ToTensorV2(),
    ])
    val_tf = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.0,0.0,0.0), std=(1.0,1.0,1.0)),
        ToTensorV2(),
    ])
    return train_tf, val_tf

# -----------------------------
# Model: U-Net (vanilla)
# -----------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, in_c=3, out_c=1, features=(64,128,256,512)):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)

        # Down path
        in_ch = in_c
        for f in features:
            self.downs.append(DoubleConv(in_ch, f))
            in_ch = f

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1]*2)

        # Up path
        rev = list(reversed(features))
        in_ch = features[-1]*2
        for f in rev:
            self.ups.append(nn.ConvTranspose2d(in_ch, f, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(in_ch, f))
            in_ch = f

        self.head = nn.Conv2d(features[0], out_c, kernel_size=1)

        # init
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skips = skips[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)              # up-conv
            skip = skips[idx//2]
            # pad if needed
            if x.shape[-2:] != skip.shape[-2:]:
                x = torch.nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)   # concat
            x = self.ups[idx+1](x)           # double conv
        logits = self.head(x)
        return logits  # logits (use with BCEWithLogits)

# -----------------------------
# Losses & Metrics
# -----------------------------
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(1,2,3))
        union = probs.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3))
        dice = (2*intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

def iou_score(logits, targets, thr=0.5):
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        preds = (probs >= thr).float()
        inter = (preds * targets).sum(dim=(1,2,3))
        union = (preds + targets - preds*targets).sum(dim=(1,2,3))
        iou = (inter / (union + 1e-6)).mean()
    return iou

def dice_score(logits, targets, thr=0.5):
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        preds = (probs >= thr).float()
        inter = (preds * targets).sum(dim=(1,2,3))
        denom = preds.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3))
        dice = (2*inter) / (denom + 1e-6)
        return dice.mean()

# -----------------------------
# Train / Validate
# -----------------------------
def train_one_epoch(model, loader, optimizer, scaler, device, bce, dice_w=0.5):
    model.train()
    running_loss, running_iou, running_dice = 0.0, 0.0, 0.0
    pbar = tqdm(loader, desc="train", leave=False)
    for imgs, msks in pbar:
        imgs, msks = imgs.to(device), msks.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            logits = model(imgs)
            loss_bce = bce(logits, msks)
            loss_dice = DiceLoss()(logits, msks)
            loss = (1 - dice_w) * loss_bce + dice_w * loss_dice
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        running_iou  += iou_score(logits, msks).item()
        running_dice += dice_score(logits, msks).item()

    n = len(loader)
    return {
        "loss": running_loss / n,
        "iou":  running_iou / n,
        "dice": running_dice / n
    }

@torch.no_grad()
def validate_one_epoch(model, loader, device, bce, dice_w=0.5):
    model.eval()
    running_loss, running_iou, running_dice = 0.0, 0.0, 0.0
    pbar = tqdm(loader, desc="valid", leave=False)
    for imgs, msks in pbar:
        imgs, msks = imgs.to(device), msks.to(device)
        logits = model(imgs)
        loss_bce = bce(logits, msks)
        loss_dice = DiceLoss()(logits, msks)
        loss = (1 - dice_w) * loss_bce + dice_w * loss_dice

        running_loss += loss.item()
        running_iou  += iou_score(logits, msks).item()
        running_dice += dice_score(logits, msks).item()

    n = len(loader)
    return {
        "loss": running_loss / n,
        "iou":  running_iou / n,
        "dice": running_dice / n
    }

# -----------------------------
# Save / Load
# -----------------------------
def save_checkpoint(path, model, optimizer, epoch, best_metric, cfg, extra=None):
    ensure_dir(os.path.dirname(path))
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "best_metric": best_metric,
        "cfg": cfg,
        "extra": extra or {}
    }, path)

def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "optim_state" in ckpt:
        optimizer.load_state_dict(ckpt["optim_state"])
    return ckpt

# -----------------------------
# Inference preview (optional)
# -----------------------------
def save_preview(model, img_path, out_path, device, img_size):
    model.eval()
    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    orig = img.copy()
    tf = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0,0,0), std=(1,1,1)),
        ToTensorV2()
    ])
    t = tf(image=img)["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(t)
        prob = torch.sigmoid(logits)[0,0].cpu().numpy()
    prob = (prob*255).astype(np.uint8)
    cv2.imwrite(out_path, prob)

# -----------------------------
# Main
# -----------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="U-Net training for building segmentation (PyTorch)")
    ap.add_argument("--train-images", type=str, required=True)
    ap.add_argument("--train-masks",  type=str, required=True)
    ap.add_argument("--val-images",   type=str, required=True)
    ap.add_argument("--val-masks",    type=str, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true", help="enable mixed precision")
    ap.add_argument("--outdir", type=str, default="outputs")
    ap.add_argument("--resume", type=str, default="", help="path to checkpoint to resume")
    ap.add_argument("--preview", type=str, default="", help="optional image path to visualize prediction after training")
    return ap.parse_args()

def main():
    cfg = vars(parse_args())
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # data
    train_tf, val_tf = build_transforms(cfg["img_size"])
    train_ds = PairDataset(cfg["train-images"], cfg["train-masks"], transform=train_tf)
    val_ds   = PairDataset(cfg["val-images"],   cfg["val-masks"],   transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch-size"], shuffle=True,
                              num_workers=cfg["num-workers"], pin_memory=torch.cuda.is_available())
    val_loader   = DataLoader(val_ds, batch_size=cfg["batch-size"], shuffle=False,
                              num_workers=cfg["num-workers"], pin_memory=torch.cuda.is_available())

    # model/optim
    model = UNet(in_c=3, out_c=1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])
    bce = nn.BCEWithLogitsLoss()

    start_epoch = 0
    best_iou = 0.0
    scaler = torch.cuda.amp.GradScaler() if (cfg["amp"] and device.type == "cuda") else None

    if cfg["resume"] and os.path.exists(cfg["resume"]):
        ckpt = load_checkpoint(cfg["resume"], model, optimizer, map_location=device)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_iou = ckpt.get("best_metric", 0.0)
        print(f"Resumed from {cfg['resume']} (epoch {start_epoch-1}, best IoU {best_iou:.4f})")

    outdir = ensure_dir(cfg["outdir"])
    best_path = os.path.join(outdir, "best_model.pth")
    last_path = os.path.join(outdir, "last_model.pth")

    history = []
    for epoch in range(start_epoch, cfg["epochs"]):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, optimizer, scaler, device, bce)
        vl = validate_one_epoch(model, val_loader, device, bce)
        dt = time.time() - t0

        log = {"epoch": epoch, "train": tr, "val": vl, "time_sec": round(dt,2)}
        history.append(log)
        print(f"[{epoch+1}/{cfg['epochs']}] "
              f"train loss {tr['loss']:.4f} | IoU {tr['iou']:.4f} | Dice {tr['dice']:.4f}  ||  "
              f"val loss {vl['loss']:.4f} | IoU {vl['iou']:.4f} | Dice {vl['dice']:.4f}  "
              f"({dt:.1f}s)")

        # save last
        save_checkpoint(last_path, model, optimizer, epoch, best_iou, cfg, extra={"history_len": len(history)})
        # save best
        if vl["iou"] > best_iou:
            best_iou = vl["iou"]
            save_checkpoint(best_path, model, optimizer, epoch, best_iou, cfg, extra={"history_len": len(history)})
            print(f"✅ New best IoU: {best_iou:.4f} -> saved to {best_path}")

    # dump history
    with open(os.path.join(outdir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # optional preview
    if cfg["preview"]:
        prev_path = os.path.join(outdir, "preview_mask.png")
        save_preview(model, cfg["preview"], prev_path, device, cfg["img_size"])
        print(f"Preview mask saved to {prev_path}")

if __name__ == "__main__":
    main()
