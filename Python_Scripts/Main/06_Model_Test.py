import os
import numpy as np
import cv2
from glob import glob
import json
from tqdm import tqdm

def calculate_iou(mask1, mask2):
    """Intersection over Union (IoU) hesaplar."""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return intersection / union if union > 0 else 0

def calculate_dice(mask1, mask2):
    """Dice Katsayısı (Dice Coefficient) hesaplar."""
    intersection = np.logical_and(mask1, mask2).sum()
    return (2 * intersection) / (mask1.sum() + mask2.sum()) if (mask1.sum() + mask2.sum()) > 0 else 0

def create_red_overlay(image, mask):
    """Orijinal görüntü üzerine kırmızı maske yerleştirir."""
    red_mask = np.zeros_like(image)
    red_mask[:, :, 2] = mask  
    
    alpha = 0.5  # Maske şeffaflığı
    overlay = cv2.addWeighted(image, 1, red_mask, alpha, 0)
    return overlay

def run_evaluation(test_image_dir, gt_mask_dir, pred_mask_dir, output_dir):
    print("Model değerlendirme süreci başlatılıyor...")

    if not all([os.path.exists(d) for d in [test_image_dir, gt_mask_dir, pred_mask_dir]]):
        print("Hata: Gerekli klasörlerden biri bulunamadı. Lütfen yolları kontrol edin.")
        return

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Düzeltilen kısım: Hem TIFF hem de PNG/JPG dosyalarını ara
    image_paths = sorted(glob(os.path.join(test_image_dir, '*.tiff')) + glob(os.path.join(test_image_dir, '*.tif')) + glob(os.path.join(test_image_dir, '*.png')) + glob(os.path.join(test_image_dir, '*.jpg')))
    
    metrics = {}
    
    for image_path in tqdm(image_paths, desc="Görüntüler işleniyor"):
        image_name = os.path.basename(image_path)
        file_name_base = os.path.splitext(image_name)[0]
        
        # Massachusetts veri seti kuralı: Görüntü ve maske aynı isme sahip
        gt_mask_path = os.path.join(gt_mask_dir, file_name_base + '.tif')
        pred_mask_path = os.path.join(pred_mask_dir, file_name_base + '_mask.png')
        
        # Gerekli tüm dosyaların var olduğundan emin ol
        if not os.path.exists(gt_mask_path) or not os.path.exists(pred_mask_path):
            print(f"Uyarı: '{file_name_base}' için maske dosyası bulunamadı, atlanıyor.")
            continue

        # Maskeleri yükle
        gt_mask = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE)
        pred_mask = cv2.imread(pred_mask_path, cv2.IMREAD_GRAYSCALE)
        
        # Maskeleri ikili formata dönüştür (0 ve 1)
        gt_mask_binary = (gt_mask > 0).astype(np.uint8)
        pred_mask_binary = (pred_mask > 0).astype(np.uint8)

        # Metrikleri hesapla
        iou = calculate_iou(gt_mask_binary, pred_mask_binary)
        dice = calculate_dice(gt_mask_binary, pred_mask_binary)

        metrics[file_name_base] = {
            "iou": round(iou, 4),
            "dice": round(dice, 4)
        }
        
        # Orijinal görüntüyü yükle
        original_image = cv2.imread(image_path)
        
        # Görsel sonucu oluştur
        overlay_image = create_red_overlay(original_image, pred_mask)
        
        # Sonucu kaydet
        output_image_path = os.path.join(output_dir, file_name_base + '_overlay.png')
        cv2.imwrite(output_image_path, overlay_image)

    # Toplam istatistikleri hesapla ve kaydet
    if metrics:
        avg_iou = np.mean([m['iou'] for m in metrics.values()])
        avg_dice = np.mean([m['dice'] for m in metrics.values()])
        
        final_stats = {
            "ortalama_iou": round(avg_iou, 4),
            "ortalama_dice": round(avg_dice, 4),
            "detayli_metrikler": metrics
        }
        
        metrics_file_path = os.path.join(output_dir, "evaluation_metrics.json")
        with open(metrics_file_path, 'w') as f:
            json.dump(final_stats, f, indent=4)
        
        print("\nDeğerlendirme tamamlandı!")
        print(f"Ortalama IoU: {avg_iou:.4f}")
        print(f"Ortalama Dice: {avg_dice:.4f}")
        print(f"Tüm metrikler '{metrics_file_path}' dosyasına kaydedildi.")
    else:
        print("\nHiçbir dosya işlenemedi. Metrikler oluşturulamadı.")


if __name__ == "__main__":
    # Proje klasör yapınıza göre yolları güncelleyin
   

    test_images = "d:/Semiautomatic_Bulding_Segmentation/Data/01_True_Ortophoto/tiff/test"
    ground_truth_masks = "d:/Semiautomatic_Bulding_Segmentation/Data/01_True_Ortophoto/tiff/test_labels"
    prediction_masks = "d:/Semiautomatic_Bulding_Segmentation/Data/05_Oriantation_File"
    output_visuals = "d:/Semiautomatic_Bulding_Segmentation/Data/02_Edited_Photos"
    
    run_evaluation(test_images, ground_truth_masks, prediction_masks, output_visuals)