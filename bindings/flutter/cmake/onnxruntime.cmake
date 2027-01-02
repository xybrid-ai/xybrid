# Bundles Microsoft's ONNX Runtime with Linux and Windows x86-64 apps, where
# Xybrid opens it at run time.
#
# The library gets a name of its own. Flutter copies the libraries of every
# plugin into one folder, and other plugins bring their own libonnxruntime.so
# or onnxruntime.dll. xybrid-core looks for this name beside the plugin
# (crates/xybrid-core/src/runtime_adapter/onnx/loader.rs).

# Sets `result` to the library, or to nothing where no build is published.
function(xybrid_onnxruntime result)
  set(${result} "" PARENT_SCOPE)
  if(FLUTTER_TARGET_PLATFORM MATCHES "arm64")
    message(WARNING "xybrid_flutter: no ONNX Runtime is bundled on arm64. ONNX models need one installed: "
      "https://github.com/xybrid-ai/xybrid/blob/master/docs/INSTALLATION.md#onnx-runtime-on-linux-and-windows")
    return()
  endif()

  # ONNX Runtime 1.23.2, unpacked from the package that
  # tools/scripts/stage_unity_desktop_ort.py pins.
  set(release v0.26.0)
  if(WIN32)
    set(asset "xybrid-${release}-windows-x86_64.onnxruntime.dll")
    set(library xybrid_onnxruntime.dll)
    set(sha256 dec964ab1ee36cc9b0ae247d13b376627992fc57dec0454354017ab8fd84f1ea)
    set(home "$ENV{USERPROFILE}")
  else()
    set(asset "xybrid-${release}-linux-x86_64.libonnxruntime.so")
    set(library libxybrid_onnxruntime.so)
    set(sha256 13ab8084954fa4a47c777880180b90810d6020f021441395712b48a75b74c68b)
    set(home "$ENV{HOME}")
  endif()

  # CargoKit's settings for a mirror and for the cache, which an empty value
  # turns off (cargokit/build_tool/lib/src/shared_artifact_cache.dart).
  set(prefix "https://github.com/xybrid-ai/xybrid/releases/download")
  if(DEFINED ENV{XYBRID_PRECOMPILED_URL_PREFIX})
    string(REGEX REPLACE "/$" "" prefix "$ENV{XYBRID_PRECOMPILED_URL_PREFIX}")
  endif()
  set(cache "")
  if(DEFINED ENV{XYBRID_PRECOMPILED_CACHE_DIR})
    file(TO_CMAKE_PATH "$ENV{XYBRID_PRECOMPILED_CACHE_DIR}" cache)
  elseif(home)
    file(TO_CMAKE_PATH "${home}/.xybrid/cache/precompiled" cache)
  endif()
  if(cache)
    string(APPEND cache "/onnxruntime-1.23.2")
  endif()

  set(path "${CMAKE_CURRENT_BINARY_DIR}/${library}")
  set(${result} "${path}" PARENT_SCOPE)
  set(actual "")
  if(EXISTS "${path}")
    file(SHA256 "${path}" actual)
  endif()
  if(NOT actual STREQUAL sha256 AND cache AND EXISTS "${cache}/${library}")
    # Not file(COPY), which skips a file with the same timestamp.
    execute_process(COMMAND "${CMAKE_COMMAND}" -E copy "${cache}/${library}" "${path}")
    file(SHA256 "${path}" actual)
  endif()
  if(actual STREQUAL sha256)
    return()
  endif()

  set(url "${prefix}/${release}/${asset}")
  foreach(attempt RANGE 1 3)
    message(STATUS "Downloading ${url}")
    file(DOWNLOAD "${url}" "${path}" INACTIVITY_TIMEOUT 60 STATUS status)
    file(SHA256 "${path}" actual)
    # 7 and 28: the host refused or timed out, which can take two minutes.
    if(actual STREQUAL sha256 OR status MATCHES "^(7|28);")
      break()
    endif()
  endforeach()
  if(NOT actual STREQUAL sha256)
    message(FATAL_ERROR "xybrid_flutter: could not download ONNX Runtime from ${url} "
      "(${status}, SHA-256 ${actual})")
  endif()

  if(cache)
    # The cache only saves time, so a folder that cannot be written is fine.
    # The rename keeps an interrupted copy out of it.
    foreach(command "make_directory;${cache}" "copy;${path};${cache}/${library}.tmp"
        "rename;${cache}/${library}.tmp;${cache}/${library}")
      execute_process(COMMAND "${CMAKE_COMMAND}" -E ${command} OUTPUT_QUIET ERROR_QUIET)
    endforeach()
  endif()
endfunction()
