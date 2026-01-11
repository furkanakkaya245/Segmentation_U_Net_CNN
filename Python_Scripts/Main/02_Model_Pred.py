import os
import numpy as np
import torch
import cv2
from PIL import Image
import json
import torch.nn.functional as F

# Kendi dosyanızdan import edin (proje dizininde olmalı)
from unet_residual_attention import ResidualAttentionUNet, val_transform, IMAGE_WIDTH, IMAGE_HEIGHT

def run_prediction(input_dir, output_stats_dir, model_path):
    print("Model tahmin süreci başlatılıyor...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        # Modeli cihaza taşı ve yükle
        model = ResidualAttentionUNet(n_classes=1).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print("Model başarıyla yüklendi.")
    except Exception as e:
        print(f"Hata: Model yüklenirken bir sorun oluştu. Hata: {e}")
        return

    if not os.path.exists(input_dir):
        print(f"Hata: Giriş klasörü bulunamadı: {input_dir}")
        return
    if not os.path.exists(output_stats_dir):
        os.makedirs(output_stats_dir)

    image_files = [f for f in os.listdir(input_dir) if f.endswith(('.jpg', '.png', '.jpeg', '.tiff'))]
    if not image_files:
        print("Giriş klasöründe işlenecek fotoğraf bulunamadı.")
        return

    prediction_stats = {}

    # Morfolojik işlemler için çekirdek (kernel) oluştur
    kernel = np.ones((3, 3), np.uint8)

    for image_name in image_files:
        image_path = os.path.join(input_dir, image_name)
        
        try:
            # Görüntüyü yükle ve işleme hazırla
            img = cv2.imread(image_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            img_resized = cv2.resize(img, (IMAGE_WIDTH, IMAGE_HEIGHT))
            augmented = val_transform(image=img_resized)
            img_tensor = augmented['image'].unsqueeze(0).to(device)

            # Model ile tahmin yap
            with torch.no_grad():
                output = model(img_tensor)

            # Tahmin çıktısını binary maskeye dönüştür (değerler 0 veya 1)
            pred_mask = (output.squeeze().cpu().numpy() > 0.5)
            
            # Maskeyi orijinal boyutuna geri getir
            original_h, original_w = img.shape[:2]
            pred_mask_resized = cv2.resize(pred_mask.astype(np.uint8), (original_w, original_h), interpolation=cv2.INTER_NEAREST)
            
            # Morfolojik işlemler için maskeyi 0-255 aralığına ölçekle
            binary_mask_255 = (pred_mask_resized * 255).astype(np.uint8)
            
            # Morfolojik Kapama (Closing) işlemini uygula: Küçük delikleri doldurur ve boşlukları kapatır
            processed_mask = cv2.morphologyEx(binary_mask_255, cv2.MORPH_CLOSE, kernel)
            
            # Yalnızca işlem görmüş maskeyi kaydet
            mask_np = processed_mask
            
            mask_filename = os.path.splitext(image_name)[0] + "_mask.png"
            mask_path = os.path.join(input_dir, mask_filename)
            
            Image.fromarray(mask_np, 'L').save(mask_path)
            print(f"'{image_name}' için maske başarıyla kaydedildi: {mask_filename}")

            # İstatistik verisi hesapla
            total_pixels = mask_np.size
            building_pixels = np.count_nonzero(mask_np)
            building_ratio = (building_pixels / total_pixels) * 100
            
            prediction_stats[image_name] = {
                "building_ratio_percent": round(building_ratio, 2),
                "predicted_mask_path": mask_path
            }

        except Exception as e:
            print(f"'{image_name}' işlenirken bir hata oluştu: {e}")
    
    stats_file_path = os.path.join(output_stats_dir, "prediction_stats.json")
    with open(stats_file_path, 'w') as f:
        json.dump(prediction_stats, f, indent=4)
    
    print(f"İstatistik verileri '{stats_file_path}' adresine kaydedildi.")
    print("Model tahmin süreci tamamlandı.")

if __name__ == "__main__":
    # Kendi yerel dizin yollarını buraya gir
    input_directory = "d:/Semiautomatic_Bulding_Segmentation/Data/06_Yeni"
    stats_directory = "d:/Semiautomatic_Bulding_Segmentation/Data/07_Orjinal_Tahmin"
    model_file_path = "d:/Semiautomatic_Bulding_Segmentation/Core/Python_Scripts/Models/best_model1_2.pth"

    
    
    run_prediction(input_directory, stats_directory, model_file_path)