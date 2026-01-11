#include <pybind11/pybind11.h>
#include <pybind11/stl.h> // C++ STL vektörleri için
#include <pybind11/numpy.h> // NumPy desteği için
#include "image_processor.h" // Kendi C++ fonksiyonumuzu dahil et

namespace py = pybind11;

// PYTHON'A GÖRÜNEN MODÜLÜ TANIMLIYORUZ
PYBIND11_MODULE(hp_image_processor, m) {
    // Modülün dokümantasyonunu belirle
    m.doc() = "C++ ile yazılmış yüksek performanslı görüntü işleme modülü.";

    // C++ fonksiyonunu PYTHON'a ekliyoruz
    // Pybind11, NumPy dizilerini otomatik olarak C++ vektörlerine çevirebilir.
    m.def("read_and_convert_to_grayscale", &read_and_convert_to_grayscale, 
          "Verilen dosya yolundan görüntüyü okur ve gri tonlamalı bir NumPy dizisi olarak döndürür.");
}