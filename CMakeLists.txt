cmake_minimum_required(VERSION 3.16)
project(Synthesizer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PORTAUDIO REQUIRED portaudio-2.0)
pkg_check_modules(FFTW REQUIRED fftw3f)

add_executable(synthesizer
    src/main.cpp
)

target_include_directories(synthesizer PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${PORTAUDIO_INCLUDE_DIRS}
    ${FFTW_INCLUDE_DIRS}
)

target_link_libraries(synthesizer PRIVATE
    ${OpenCV_LIBS}
    ${PORTAUDIO_LIBRARIES}
    ${FFTW_LIBRARIES}
)

target_compile_options(synthesizer PRIVATE
    ${PORTAUDIO_CFLAGS_OTHER}
    ${FFTW_CFLAGS_OTHER}
)
