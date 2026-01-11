# Automated Building Extraction from Aerial Imagery using U-Net

This project focuses on the **Semantic Segmentation** of urban structures using the **Massachusetts Buildings Dataset**. By implementing the **U-Net** deep learning architecture, the workflow automates the extraction of building footprints from high-resolution aerial imagery, bridging the gap between Computer Vision and Geomatics Engineering.

## Project Overview
The core of this project is the U-Net convolutional neural network, specifically optimized for precise localization in remote sensing tasks. The model learns to classify pixels as "Building" or "Background" by capturing both high-level context and low-level spatial features.



## Directory Structure & Scientific Workflow
The project follows a rigorous 7-stage hierarchy to ensure traceability and spatial integrity:

1. **`01_True_Ortophoto`**: High-resolution, geometrically corrected input imagery (RGB).
2. **`02_Edited_Photos`**: Pre-processed and augmented images for model training.
3. **`03_Edited_Raster_Underlay`**: Reference rasters for visual validation and spatial reference.
4. **`04_Vector_Output`**: Final digitized building footprints in GIS-compatible vector format.
5. **`05_Orientation_File`**: Metadata and exterior orientation parameters essential for maintaining real-world coordinates.
6. **`06_Yeni`**: Latest experimental results and inference tests.
7. **`07_Orjinal_Tahmin`**: Raw binary masks and probability maps directly produced by the U-Net.

## Methodology
* **Data Handling**: Systematic tiling of the Massachusetts dataset to optimize GPU memory usage.
* **Deep Learning**: Implementation of U-Net with skip connections to preserve fine-grained building edges.
* **Geospatial Integration**: Unlike standard CV projects, this pipeline uses orientation files to ensure that predicted masks are georeferenced accurately.
* **Post-Processing**: Conversion of raster predictions (`07`) into clean, usable vector data (`04`).

## Prerequisites
* Python 3.x
* TensorFlow / PyTorch
* GDAL / Rasterio (for geospatial data handling)
* QGIS (for final visualization)

## Performance Metrics
The model is evaluated based on **Intersection over Union (IoU)** and **Dice Coefficient**, focusing on minimizing false positives in dense urban environments.
