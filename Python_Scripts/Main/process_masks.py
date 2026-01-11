# 07_Process_Masks.py

import cv2
import numpy as np
import os
import rasterio
from rasterio.features import shapes
from shapely.geometry import Polygon
from shapely.ops import unary_union
import fiona

# Ayar dosyamızı içe aktarıyoruz
from config import DATA_DIR, OUTPUT_DIR, MASK_SUFFIX, MORPH_KERNEL_SIZE, TARGET_MASK_VALUES, DELETE_PREVIOUS_OUTPUTS, POINT_CONVERSION_THRESHOLD_SQM, MIN_POLYGON_AREA_SQM, SQUARE_UP_POLYGONS

def delete_previous_outputs():
    """Önceki çalıştırmadan kalan tüm Shapefile çıktılarını siler."""
    if DELETE_PREVIOUS_OUTPUTS:
        print("Önceki çıktı dosyaları siliniyor...")
        for filename in os.listdir(OUTPUT_DIR):
            if filename.endswith(('.shp', '.shx', '.dbf', '.prj', '.cpg')):
                file_path = os.path.join(OUTPUT_DIR, filename)
                os.remove(file_path)
                print(f"    '{filename}' silindi.")

def process_masks_to_vectors():
    """
    Belirtilen dizindeki maske dosyalarını işler, morfolojik işlemler uygular
    ve vektörel verilere (Poligon ve Nokta) dönüştürür.
    """
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    if DELETE_PREVIOUS_OUTPUTS:
        delete_previous_outputs()

    mask_files = [f for f in os.listdir(DATA_DIR) if f.endswith(f'{MASK_SUFFIX}.png')]

    if not mask_files:
        print(f"'{MASK_SUFFIX}.png' soneki ile biten maske dosyası bulunamadı.")
        return

    for mask_file in mask_files:
        print(f"'{mask_file}' dosyası işleniyor...")

        original_tif_path = os.path.join(DATA_DIR, mask_file.replace(f'{MASK_SUFFIX}.png', '.tiff'))
        
        if not os.path.exists(original_tif_path):
            print(f"UYARI: '{original_tif_path}' bulunamadı. Bu maske için konum bilgisi eksik.")
            continue
        
        with rasterio.open(original_tif_path) as src:
            transform = src.transform
            crs = src.crs

        mask_path = os.path.join(DATA_DIR, mask_file)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        binary_mask = np.zeros_like(mask, dtype=np.uint8)
        for val in TARGET_MASK_VALUES:
            binary_mask[mask == val] = 255
            
        kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
        processed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        processed_mask = cv2.morphologyEx(processed_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        all_raw_polygons = []
        for geom, value in shapes(processed_mask, mask=processed_mask, transform=transform):
            if value in TARGET_MASK_VALUES:
                try:
                    poly = Polygon(geom['coordinates'][0])
                    if poly.is_valid and not poly.is_empty:
                        all_raw_polygons.append(poly)
                except Exception as e:
                    print(f"UYARI: {mask_file} için poligon oluşturulurken hata oluştu. Hata: {e}")
        
        if not all_raw_polygons:
            print(f"'{mask_file}' için herhangi bir obje bulunamadı.")
            continue

        merged_polygons = unary_union(all_raw_polygons)

        if merged_polygons.geom_type == 'MultiPolygon':
            final_polygons = list(merged_polygons.geoms)
        else:
            final_polygons = [merged_polygons]

        polygons_to_save = []
        points_to_save = []
        object_id = 1
        for poly in final_polygons:
            area_sqm = poly.area
            
            if area_sqm < MIN_POLYGON_AREA_SQM:
                continue

            # Poligonları en yakın dikdörtgen şekle yuvarla
            if SQUARE_UP_POLYGONS:
                poly = poly.minimum_rotated_rectangle

            if area_sqm <= POINT_CONVERSION_THRESHOLD_SQM:
                points_to_save.append({
                    'geometry': {'type': 'Point', 'coordinates': (poly.centroid.x, poly.centroid.y)},
                    'properties': {'id': object_id}
                })
            else:
                polygons_to_save.append({
                    'geometry': {'type': 'Polygon', 'coordinates': [list(poly.exterior.coords)]},
                    'properties': {'id': object_id, 'area_sqm': area_sqm}
                })
            object_id += 1

        if polygons_to_save:
            polygon_schema = {
                'geometry': 'Polygon', 
                'properties': {'id': 'int', 'area_sqm': 'float'}
            }
            output_polygon_path = os.path.join(OUTPUT_DIR, mask_file.replace(f'{MASK_SUFFIX}.png', '.shp'))
            
            with fiona.open(output_polygon_path, 'w', driver='ESRI Shapefile', crs=crs, schema=polygon_schema) as collection:
                collection.writerecords(polygons_to_save)
            print(f"{len(polygons_to_save)} adet poligon '{output_polygon_path}' dosyasına başarıyla kaydedildi.")

        if points_to_save:
            point_schema = {'geometry': 'Point', 'properties': {'id': 'int'}}
            output_point_path = os.path.join(OUTPUT_DIR, mask_file.replace(f'{MASK_SUFFIX}.png', '_points.shp'))

            with fiona.open(output_point_path, 'w', driver='ESRI Shapefile', crs=crs, schema=point_schema) as collection:
                collection.writerecords(points_to_save)
            print(f"{len(points_to_save)} adet nokta '{output_point_path}' dosyasına başarıyla kaydedildi.")

if __name__ == '__main__':
    process_masks_to_vectors()