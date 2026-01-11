import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QFileDialog, QVBoxLayout, QWidget
from qgis.core import QgsApplication, QgsRasterLayer, QgsProject, QgsVectorLayer
from qgis.gui import QgsMapCanvas

# ------------------------------
# 1. QGIS uygulamasını başlat
# ------------------------------
QgsApplication.setPrefixPath(r"C:\Program Files\QGIS 3.34.11", True)  # QGIS kurulum yolunu değiştir
qgs = QgsApplication([], False)
qgs.initQgis()

# ------------------------------
# 2. PyQt5 Ana Pencere
# ------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bina Segmentasyonu Prototipi")
        self.resize(800, 600)

        # MapCanvas (QGIS harita alanı)
        self.canvas = QgsMapCanvas()
        self.canvas.setCanvasColor("white")
        
        # Butonlar
        self.load_button = QPushButton("Görüntü Yükle")
        self.load_button.clicked.connect(self.load_raster)
        
        self.predict_button = QPushButton("Tahmin Başlat")
        self.predict_button.clicked.connect(self.run_prediction)
        
        # Layout
        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        layout.addWidget(self.load_button)
        layout.addWidget(self.predict_button)
        
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.raster_layer = None
        self.pred_layer = None

    # ------------------------------
    # Raster Yükleme Fonksiyonu
    # ------------------------------
    def load_raster(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Raster Seç", "", "TIFF (*.tif *.tiff)")
        if file_path:
            self.raster_layer = QgsRasterLayer(file_path, "Ortofoto")
            if self.raster_layer.isValid():
                QgsProject.instance().addMapLayer(self.raster_layer)
                self.canvas.setLayers([self.raster_layer])
                self.canvas.zoomToFullExtent()
            else:
                print("Geçersiz raster dosyası")

    # ------------------------------
    # Tahmin Fonksiyonu (Placeholder)
    # ------------------------------
    def run_prediction(self):
        if not self.raster_layer:
            print("Önce raster yükleyin")
            return
        
        # Burada PyTorch model entegrasyonu yapılacak
        # Örnek: pred_mask oluşturuldu ve shapefile olarak kaydedildi
        # self.pred_layer = QgsVectorLayer("path_to_predicted_mask.shp", "Tahmin Maskesi", "ogr")
        
        # Placeholder: raster katmanı üzerine dummy layer ekleme
        # self.pred_layer = QgsVectorLayer("Polygon?crs=EPSG:4326", "Dummy Tahmin", "memory")
        # QgsProject.instance().addMapLayer(self.pred_layer)
        
        print("Tahmin çalıştırıldı (placeholder)")

# ------------------------------
# 3. Uygulama Çalıştır
# ------------------------------
app = QApplication(sys.argv)
window = MainWindow()
window.show()
app.exec_()

# QGIS uygulamasını kapat
qgs.exitQgis()
