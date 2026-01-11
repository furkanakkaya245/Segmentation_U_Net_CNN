import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as F

class veriYukle(Dataset):
    def __init__(self, image_dir, mask_dir, augment=True, patch_size=512):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.augment = augment
        self.patch_size = patch_size

        self.images = sorted(os.listdir(image_dir))
        self.masks = sorted(os.listdir(mask_dir))

        # Normalizasyon: uydu görüntüleri RGB
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.images)

    def random_augment(self, image, mask):
        if random.random() > 0.5:
            image = F.hflip(image)
            mask = F.hflip(mask)
        if random.random() > 0.5:
            image = F.vflip(image)
            mask = F.vflip(mask)
        angle = random.choice([0, 90, 180, 270])
        if angle != 0:
            image = F.rotate(image, angle)
            mask = F.rotate(mask, angle)
        color_jitter = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)
        image = color_jitter(image)
        return image, mask

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # grayscale mask

        if self.augment:
            image, mask = self.random_augment(image, mask)

        # Patch crop
        if self.patch_size is not None:
            w, h = image.size
            if w > self.patch_size or h > self.patch_size:
                left = random.randint(0, w - self.patch_size)
                top = random.randint(0, h - self.patch_size)
                image = image.crop((left, top, left + self.patch_size, top + self.patch_size))
                mask = mask.crop((left, top, left + self.patch_size, top + self.patch_size))

        # Tensor dönüşümü ve normalizasyon
        image = self.to_tensor(image)
        image = self.normalize(image)
        mask = self.to_tensor(mask)  # 0-1 arası float tensor

        # Maskeye channel ekle (BCEWithLogitsLoss için)
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)  # (1,H,W)

        mask = mask.float()  # kesin float yap

        return image, mask
print("Veriler Yuklendi...")