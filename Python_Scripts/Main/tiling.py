import os
import rasterio
from rasterio.windows import Window
import numpy as np

def create_tiles(image_path, output_dir, tile_size, overlap_size=50):
    """
    Büyük bir görüntü dosyasını, küçük, örtüşen ve sabit boyutlu parçalara böler.
    image_path: Orijinal TIFF/TIF dosyasının yolu.
    output_dir: Çıktı parçalarının kaydedileceği klasör.
    tile_size: Parçaların piksel cinsinden boyutu (örneğin 512).
    overlap_size: Parçalar arasındaki örtüşme miktarı (piksel).
    """
    
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    
    try:
        with rasterio.open(image_path) as src_img:
            print(f"--> '{os.path.basename(image_path)}' dosyası başarıyla açıldı.")
            
            width = src_img.width
            height = src_img.height
            
            step_size = tile_size - overlap_size

            tile_counter = 1
            for i in range(0, height, step_size):
                for j in range(0, width, step_size):
                    x_start = j
                    y_start = i
                    
                    window = Window(x_start, y_start, tile_size, tile_size)
                    
                    read_width = min(tile_size, width - x_start)
                    read_height = min(tile_size, height - y_start)
                    read_window = Window(x_start, y_start, read_width, read_height)
                    
                    try:
                        # TÜM BANTLARI OKU: indexes=src_img.indexes
                        tile_data = src_img.read(window=read_window, indexes=src_img.indexes)
                    except rasterio.errors.RasterioIOError:
                        continue

                    # Doldurma (padding) işlemini yap
                    if tile_data.shape[1] < tile_size or tile_data.shape[2] < tile_size:
                        pad_width = tile_size - tile_data.shape[2]
                        pad_height = tile_size - tile_data.shape[1]
                        
                        pad_value = src_img.nodata if src_img.nodata is not None else 0
                        
                        tile_data = np.pad(
                            tile_data,
                            ((0, 0), (0, pad_height), (0, pad_width)),
                            mode='constant',
                            constant_values=pad_value
                        )

                    output_tile_path = os.path.join(output_dir, f"{base_name}_{tile_counter}.tiff")
                    
                    if tile_data.shape[1] > 0 and tile_data.shape[2] > 0:
                        out_meta = src_img.meta.copy()
                        out_meta.update({
                            "driver": "GTiff",
                            "height": tile_size,
                            "width": tile_size,
                            "transform": src_img.window_transform(window),
                            "count": src_img.profile['count'],
                            "dtype": src_img.profile['dtype']
                        })

                        with rasterio.open(output_tile_path, "w", **out_meta) as dest:
                            dest.write(tile_data)
                            print(f"----> '{os.path.basename(output_tile_path)}' dosyası başarıyla kaydedildi.")
                    
                    tile_counter += 1

    except Exception as e:
        print(f"HATA: '{os.path.basename(image_path)}' dosyası işlenirken bir sorun oluştu.")
        print(f"Hata detayı: {e}")
        print("Lütfen dosya yolunun doğru olduğundan ve dosyanın bozuk olmadığından emin olun.")

if __name__ == "__main__":
    # --- AYARLARI BURADA YAPIN ---
    OUTPUT_TILES_DIR = 'd:/Semiautomatic_Bulding_Segmentation/Data/06_Yeni'
    INPUT_DATA_DIR = 'd:/Semiautomatic_Bulding_Segmentation/Data/01_True_Ortophoto/Orjinal_Ortofoto'
    TILE_SIZE = 512
    OVERLAP_SIZE = 50

    # --- KOD BAŞLANGICI ---
    if not os.path.exists(OUTPUT_TILES_DIR):
        try:
            os.makedirs(OUTPUT_TILES_DIR)
            print(f"'{OUTPUT_TILES_DIR}' klasörü oluşturuldu.")
        except OSError as e:
            print(f"HATA: '{OUTPUT_TILES_DIR}' klasörü oluşturulamadı. Hata: {e}")
            exit()

    print("Büyük fotoğraf dosyaları parçalanıyor...")
    
    images_to_tile = [f for f in os.listdir(INPUT_DATA_DIR) if f.lower().endswith(('.tiff', '.tif'))]
    
    if not images_to_tile:
        print(f"UYARI: '{INPUT_DATA_DIR}' klasöründe .tiff veya .tif uzantılı dosya bulunamadı.")
    else:
        print(f"Toplam {len(images_to_tile)} adet dosya bulundu ve işlenecek.")
    
    for image_file in images_to_tile:
        image_path = os.path.join(INPUT_DATA_DIR, image_file)
        print(f"\n'{image_file}' dosyası işleniyor...")
        create_tiles(image_path, OUTPUT_TILES_DIR, TILE_SIZE, OVERLAP_SIZE)

    print("\nParçalama işlemi tamamlandı!")