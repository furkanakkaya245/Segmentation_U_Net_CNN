import os
import shutil
import random

def load_data_for_processing(source_dir, destination_dir, num_files_to_load=5):
    # Kaynak ve hedef klasörlerin var olduğundan emin ol
    if not os.path.exists(source_dir):
        print(f"Hata: Kaynak klasör bulunamadı: {source_dir}")
        return
    if not os.path.exists(destination_dir):
        os.makedirs(destination_dir)
        print(f"Hedef klasör oluşturuldu: {destination_dir}")

    # Kaynak klasördeki dosyaları listele
    all_files = [f for f in os.listdir(source_dir) if os.path.isfile(os.path.join(source_dir, f))]
    
    if not all_files:
        print("Hata: Kaynak klasörde dosya bulunamadi.")
        return

    # İşlenecek dosyaları seç
    if num_files_to_load > len(all_files):
        files_to_load = all_files
    else:
        files_to_load = random.sample(all_files, num_files_to_load)

    # Dosyaları kopyala
    print(f"{len(files_to_load)} dosya kopyalaniyor...")
    for file_name in files_to_load:
        source_path = os.path.join(source_dir, file_name)
        destination_path = os.path.join(destination_dir, file_name)
        shutil.copy(source_path, destination_path)
        print(f"- {file_name} kopyalandi.")

    print("Veri yükleme işlemi tamamlandi.")

if __name__ == "__main__":
    # Proje klasörünüzdeki yolları tanımlayın
    # Verilerinizin olduğu klasör
    true_ortophoto_dir = "D:\Semiautomatic_Bulding_Segmentation/Data/01_True_Ortophoto/tiff/test" 
    # Verileri işleyeceğiniz klasör
    edited_photos_dir = "D:\Semiautomatic_Bulding_Segmentation/Data/05_Oriantation_File" 

    # Fonksiyonu çalıştırın (örneğin 5 fotoğraf için)
    load_data_for_processing(true_ortophoto_dir, edited_photos_dir, num_files_to_load=10)