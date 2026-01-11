# processing_core.py

import cv2
import numpy as np
import os
import rasterio
from rasterio.features import shapes
from shapely.geometry import Polygon
from shapely.ops import unary_union
import fiona

def process_masks_to_vectors(config, console_callback=None):
    """
    Belirtilen dizindeki maske dosyalarını işler ve vektörel verilere dönüştürür.
    config: Ayarları içeren bir sözlük.
    console_callback: Konsol çıktısını GUI'ye iletmek için kullanılan fonksiyon.
    """
    
    def log(message):
        if console_callback:
            console_callback(message + "\n")
        else:
            print(message)
            
    # Ayarları sözlükten al
    data_dir = config['data_dir']
    output_dir = config['output_dir']
    mask_suffix = '_mask' # Sabit sonek
    morph_kernel_size = int(config['morph_kernel_size'])
    target_mask_values = [255] # Sabit piksel değeri
    delete_previous_outputs = True # Sabit ayar
    point_conversion_threshold_sqm = float(config['point_conversion_threshold_sqm'])
    min_polygon_area_sqm = float(config['min_polygon_area_sqm'])
    square_up_polygons = bool(config['square_up_polygons'])

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    if delete_previous_outputs:
        log("Önceki çıktı dosyaları siliniyor...")
        for filename in os.listdir(output_dir):
            if filename.endswith(('.shp', '.shx', '.dbf', '.prj', '.cpg')):
                file_path = os.path.join(output_dir, filename)
                os.remove(file_path)
                log(f"    '{filename}' silindi.")

    mask_files = [f for f in os.listdir(data_dir) if f.endswith(f'{mask_suffix}.png')]

    if not mask_files:
        log(f"'{mask_suffix}.png' soneki ile biten maske dosyası bulunamadı.")
        return

    for mask_file in mask_files:
        log(f"\n'{mask_file}' dosyası işleniyor...")

        original_tif_path = os.path.join(data_dir, mask_file.replace(f'{mask_suffix}.png', '.tiff'))
        
        if not os.path.exists(original_tif_path):
            log(f"UYARI: '{original_tif_path}' bulunamadı. Bu maske için konum bilgisi eksik.")
            continue
        
        with rasterio.open(original_tif_path) as src:
            transform = src.transform
            crs = src.crs

        mask_path = os.path.join(data_dir, mask_file)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        binary_mask = np.zeros_like(mask, dtype=np.uint8)
        for val in target_mask_values:
            binary_mask[mask == val] = 255
            
        kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
        processed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        processed_mask = cv2.morphologyEx(processed_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        all_raw_polygons = []
        for geom, value in shapes(processed_mask, mask=processed_mask, transform=transform):
            if value in target_mask_values:
                try:
                    poly = Polygon(geom['coordinates'][0])
                    if poly.is_valid and not poly.is_empty:
                        all_raw_polygons.append(poly)
                except Exception as e:
                    log(f"UYARI: {mask_file} için poligon oluşturulurken hata oluştu. Hata: {e}")
        
        if not all_raw_polygons:
            log(f"'{mask_file}' için herhangi bir obje bulunamadı.")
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
            
            if area_sqm < min_polygon_area_sqm:
                continue

            if square_up_polygons:
                poly = poly.minimum_rotated_rectangle

            if area_sqm <= point_conversion_threshold_sqm:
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
            output_polygon_path = os.path.join(output_dir, mask_file.replace(f'{mask_suffix}.png', '.shp'))
            
            with fiona.open(output_polygon_path, 'w', driver='ESRI Shapefile', crs=crs, schema=polygon_schema) as collection:
                collection.writerecords(polygons_to_save)
            log(f"{len(polygons_to_save)} adet poligon '{output_polygon_path}' dosyasına başarıyla kaydedildi.")
            log(f"Son id: {object_id - 1}")


        if points_to_save:
            point_schema = {'geometry': 'Point', 'properties': {'id': 'int'}}
            output_point_path = os.path.join(output_dir, mask_file.replace(f'{mask_suffix}.png', '_points.shp'))

            with fiona.open(output_point_path, 'w', driver='ESRI Shapefile', crs=crs, schema=point_schema) as collection:
                collection.writerecords(points_to_save)
            log(f"{len(points_to_save)} adet nokta '{output_point_path}' dosyasına başarıyla kaydedildi.")