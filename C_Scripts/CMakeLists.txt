# CMake'in en az 3.10 sürümünü kullanacağını belirtir.
cmake_minimum_required(VERSION 3.10)

# Projenin adını ve C++ dilini kullandığını belirtir.
project(ImageUtilsProject LANGUAGES CXX)

# C++ standartını 17 olarak belirler. (Vector dahil STL kütüphaneleri için gereklidir.)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# OpenCV kütüphanesini bul
find_package(OpenCV REQUIRED)

# Pybind11 kütüphanesini bul ve Python'ı içe aktar.
find_package(pybind11 REQUIRED)

# Pybind11 modülünü oluştur. Bu, C++ kaynak dosyalarımızı Python için bir kütüphaneye dönüştürecektir.
pybind11_add_module(hp_image_processor
    c_plus_plus/src/image_processor.cpp
    c_plus_plus/src/bindings.cpp
)

# Gerekli başlık dosyalarını (headers) belirtir.
target_include_directories(hp_image_processor PUBLIC
    c_plus_plus/include
)

# Kütüphaneleri (Pybind11 ve OpenCV) bağlar.
target_link_libraries(hp_image_processor PUBLIC
    pybind11::embed
    ${OpenCV_LIBS}
)