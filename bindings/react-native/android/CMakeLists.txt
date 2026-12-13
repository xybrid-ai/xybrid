cmake_minimum_required(VERSION 3.13)
project(xybridreactnative)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# jsi, reactnative (BindingsInstallerHolder) and fbjni come from the host
# app's React Native as prefab packages; nothing is vendored here.
find_package(ReactAndroid REQUIRED CONFIG)
find_package(fbjni REQUIRED CONFIG)

add_library(xybridreactnative SHARED
  ../cpp/XybridByteStore.cpp
  ../cpp/XybridBytesJSI.cpp
  src/main/cpp/XybridBytesAndroid.cpp
)

target_include_directories(xybridreactnative PRIVATE ../cpp)

target_link_libraries(xybridreactnative
  ReactAndroid::jsi
  ReactAndroid::reactnative
  fbjni::fbjni
)
