import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Colab dosyanızdan gerekli sınıfları ve fonksiyonları import edin
import sys
sys.path.append('/content/drive/MyDrive/derin_ogrenme_projesi')
from unet_residual_attention_colab import ResidualAttentionUNet, MassachusettsDataset, val_transform, train_model

def run_feedback_training(model_path, new_data_dir, save_path):
    print("Geri besleme döngüsü başlatılıyor...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        model = ResidualAttentionUNet(n_classes=1).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model başarıyla yüklendi ve eğitime hazır.")
    except Exception as e:
        print(f"Hata: Model yüklenirken bir sorun oluştu. Hata: {e}")
        return

    # Operatör düzeltmelerinin geleceği varsayılan klasör
    feedback_image_dir = os.path.join(new_data_dir, "corrected_images")
    feedback_mask_dir = os.path.join(new_data_dir, "corrected_labels")

    if not os.path.exists(feedback_image_dir) or not os.path.exists(feedback_mask_dir):
        print("Uyarı: Düzeltilmiş veri klasörleri bulunamadı. Simülasyon devam ediyor.")
        feedback_dataset = MassachusettsDataset(feedback_image_dir, feedback_mask_dir, transform=val_transform)
        feedback_loader = DataLoader(feedback_dataset, batch_size=8, shuffle=True, num_workers=2)

    # Önceki eğitimden aldığınız bilgileri kullanarak, yeniden eğitimin daha kısa ve hızlı olması için
    # epoch sayısını ve öğrenme hızını düşürdük.
    train_model(model, feedback_loader, feedback_loader, device, epochs=10, lr=1e-5, save_path=save_path)
    
    print("Geri besleme döngüsü tamamlandı.")
    print(f"Yeniden eğitilmiş model: {save_path}")

if __name__ == "__main__":
    from google.colab import drive
    drive.mount('/content/drive')

    base_dir = '/content/drive/MyDrive/Semiautomatic_Bulding_Segmentation/Data'
    initial_model_path = '/content/drive/MyDrive/Semiautomatic_Bulding_Segmentation/Models/best_model1_3.pth'
    feedback_data_directory = os.path.join(base_dir, '06_Feedback_Data')
    retrained_model_path = '/content/drive/MyDrive/Semiautomatic_Bulding_Segmentation/Models/retrained_model.pth'
    
    run_feedback_training(initial_model_path, feedback_data_directory, retrained_model_path)