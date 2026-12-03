cmake_minimum_required(VERSION 3.16)
project(glc_uni_core VERSION 1.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(GLC_UNI_BUILD_SHARED "Build shared library (.dll/.so/.dylib)" ON)
option(GLC_UNI_BUILD_STATIC "Build static library (.lib/.a)" ON)
option(GLC_UNI_BUILD_PACKAGE "Build the POSIX mixed128 package reader and C ABI" OFF)

if(GLC_UNI_BUILD_SHARED)
  add_library(glc_uni_core SHARED glc_uni_core.c glc_uni_eshkol.c glc_mixed128.c glc_kv_cache.c)
  target_compile_definitions(glc_uni_core PRIVATE GLC_UNI_BUILDING_DLL)
  target_include_directories(glc_uni_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  if(MSVC)
    target_compile_options(glc_uni_core PRIVATE /O2 /W4 /WX /fp:precise)
  elseif(MINGW)
    # Statically link C runtime on MinGW so Windows DLL has zero external libwinpthread/libgcc deps.
    target_compile_options(glc_uni_core PRIVATE -O3 -Wall -Wextra -Werror -ffp-contract=off)
    target_link_options(glc_uni_core PRIVATE -static -static-libgcc)
  else()
    target_compile_options(glc_uni_core PRIVATE -O3 -fPIC -Wall -Wextra -Werror -ffp-contract=off)
    if(NOT APPLE)
      target_link_libraries(glc_uni_core PRIVATE m)
    endif()
  endif()
endif()

if(GLC_UNI_BUILD_STATIC)
  add_library(glc_uni_core_static STATIC glc_uni_core.c glc_uni_eshkol.c glc_mixed128.c glc_kv_cache.c)
  target_compile_definitions(glc_uni_core_static PUBLIC GLC_UNI_STATIC)
  target_include_directories(glc_uni_core_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  if(MSVC)
    target_compile_options(glc_uni_core_static PRIVATE /O2 /W4 /WX /fp:precise)
  else()
    target_compile_options(glc_uni_core_static PRIVATE -O3 -fPIC -Wall -Wextra -Werror -ffp-contract=off)
  endif()
endif()

if(GLC_UNI_BUILD_PACKAGE)
  if(NOT UNIX)
    message(FATAL_ERROR "The mixed128 package reader uses POSIX directory descriptors")
  endif()
  enable_language(CXX)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(GLC_JANSSON REQUIRED IMPORTED_TARGET jansson>=2.12)
  add_library(glc_mixed128_package SHARED package/glc_mixed128_package.cpp)
  target_compile_features(glc_mixed128_package PRIVATE cxx_std_17)
  target_include_directories(glc_mixed128_package PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/package)
  if(TARGET glc_uni_core)
    target_link_libraries(glc_mixed128_package PUBLIC glc_uni_core)
  elseif(TARGET glc_uni_core_static)
    set_target_properties(glc_uni_core_static PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(glc_mixed128_package PUBLIC glc_uni_core_static)
  else()
    message(FATAL_ERROR "The package reader requires the native mixed128 codec")
  endif()
  target_link_libraries(glc_mixed128_package PRIVATE OpenSSL::Crypto PkgConfig::GLC_JANSSON)
  add_executable(glc_mixed128_package_probe EXCLUDE_FROM_ALL tests/mixed128_package_probe.cpp)
  target_compile_features(glc_mixed128_package_probe PRIVATE cxx_std_17)
  target_link_libraries(glc_mixed128_package_probe PRIVATE glc_mixed128_package)
endif()

option(GLC_UNI_BUILD_CUDA "Build NVIDIA CUDA device kernels (BW16, GLC-KV, GDN, mixed128)" OFF)
option(GLC_UNI_BUILD_HIP "Build AMD ROCm/HIP device kernels (BW16, GLC-KV, GDN, mixed128)" OFF)
option(GLC_UNI_BUILD_VULKAN "Build cross-vendor Vulkan 1.1 Compute kernels (Intel Arc/Xe, AMD, NVIDIA, Apple MoltenVK)" OFF)
option(GLC_UNI_BUILD_METAL "Build native Apple Silicon Metal compute kernels (macOS)" OFF)
if(GLC_UNI_BUILD_CUDA AND GLC_UNI_BUILD_HIP)
  message(FATAL_ERROR "Select one of CUDA or HIP per build directory")
endif()
if(GLC_UNI_BUILD_CUDA OR GLC_UNI_BUILD_HIP)
  if(GLC_UNI_BUILD_HIP)
    if(CMAKE_VERSION VERSION_LESS 3.21)
      message(FATAL_ERROR "HIP language support requires CMake 3.21")
    endif()
    enable_language(HIP)
    set_source_files_properties(
      cuda_hip/glc_mixed128.cu
      cuda_hip/glc_uni_kernels.cu
      cuda_hip/glc_kv_cache.cu
      cuda_hip/glc_uni_bidec_gdn.cu
      PROPERTIES LANGUAGE HIP
    )
  else()
    enable_language(CUDA)
  endif()
  add_library(glc_mixed128_gpu SHARED cuda_hip/glc_mixed128.cu)
  set_target_properties(glc_mixed128_gpu PROPERTIES CUDA_STANDARD 17 HIP_STANDARD 17)
  if(GLC_UNI_BUILD_CUDA)
    add_library(glc_uni_cuda SHARED cuda_hip/glc_uni_kernels.cu cuda_hip/glc_kv_cache.cu)
    set_target_properties(glc_uni_cuda PROPERTIES CUDA_STANDARD 17)
  else()
    add_library(glc_uni_hip SHARED cuda_hip/glc_uni_kernels.cu cuda_hip/glc_kv_cache.cu)
    set_target_properties(glc_uni_hip PROPERTIES HIP_STANDARD 17)
  endif()
  add_library(glc_uni_bidec_gdn SHARED cuda_hip/glc_uni_bidec_gdn.cu)
  set_target_properties(glc_uni_bidec_gdn PROPERTIES CUDA_STANDARD 17 HIP_STANDARD 17)
endif()

if(GLC_UNI_BUILD_VULKAN)
  find_package(Vulkan REQUIRED)
  find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)
  set(GLC_VK_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/vulkan_spv")
  file(MAKE_DIRECTORY "${GLC_VK_GEN_DIR}")
  set(GLC_VK_SHADERS
    bw16_gsr64_gemv
    bw16_huff_gsr64_gemv
    glc_kv_flash_decode_gqa
    mixed128_gemv
  )
  set(GLC_VK_SPV_HEADERS)
  foreach(SH IN LISTS GLC_VK_SHADERS)
    set(SH_SRC "${CMAKE_CURRENT_SOURCE_DIR}/vulkan/shaders/${SH}.comp")
    set(SH_HDR "${GLC_VK_GEN_DIR}/${SH}_spv.h")
    add_custom_command(
      OUTPUT "${SH_HDR}"
      COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.1 --vn "${SH}_spv" "${SH_SRC}" -o "${SH_HDR}"
      DEPENDS "${SH_SRC}"
      COMMENT "Compiling Vulkan SPIR-V shader ${SH}.comp"
    )
    list(APPEND GLC_VK_SPV_HEADERS "${SH_HDR}")
  endforeach()
  add_library(glc_uni_vulkan SHARED vulkan/glc_uni_vulkan.c ${GLC_VK_SPV_HEADERS})
  target_include_directories(glc_uni_vulkan PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/vulkan" PRIVATE "${GLC_VK_GEN_DIR}")
  target_link_libraries(glc_uni_vulkan PUBLIC Vulkan::Vulkan)
  if(NOT MSVC)
    target_compile_options(glc_uni_vulkan PRIVATE -O3 -fPIC -Wall -Wextra -Werror)
  endif()
  add_executable(glc_uni_vulkan_parity_test vulkan/tests/test_vulkan_parity.c)
  target_link_libraries(glc_uni_vulkan_parity_test PRIVATE glc_uni_vulkan)
  if(NOT MSVC AND NOT APPLE)
    target_link_libraries(glc_uni_vulkan_parity_test PRIVATE m)
  endif()
endif()

# A cross driver can otherwise emit a loadable-looking .so with an unresolved
# runtime registration callback (e.g. atexit). The target install still checks
# dlopen against the real deployment's shared libraries.
option(GLC_UNI_CHECK_LINUX_LINK "Reject undefined references in production Linux decoder links" OFF)
if(GLC_UNI_CHECK_LINUX_LINK)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Strict ELF linking requires a Linux target")
  endif()
  foreach(library IN ITEMS glc_uni_core glc_mixed128_gpu)
    if(TARGET ${library})
      target_link_options(${library} PRIVATE "LINKER:-z,defs")
    endif()
  endforeach()
endif()

if(GLC_UNI_BUILD_METAL)
  if(NOT APPLE)
    message(FATAL_ERROR "GLC_UNI_BUILD_METAL is supported on Apple platforms only")
  endif()
  enable_language(OBJCXX)
  set(GLC_MTL_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/metal_gen")
  file(MAKE_DIRECTORY "${GLC_MTL_GEN_DIR}")
  set(GLC_MTL_HDR "${GLC_MTL_GEN_DIR}/glc_uni_metal_src.h")
  add_custom_command(
    OUTPUT "${GLC_MTL_HDR}"
    COMMAND "${CMAKE_COMMAND}" -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/metal/glc_uni_metal.metal -DDST=${GLC_MTL_HDR} -P ${CMAKE_CURRENT_SOURCE_DIR}/metal/embed_msl.cmake
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/metal/glc_uni_metal.metal"
    COMMENT "Embedding Apple Metal shader source glc_uni_metal.metal"
  )
  add_library(glc_uni_metal SHARED metal/glc_uni_metal.mm ${GLC_MTL_HDR})
  target_include_directories(glc_uni_metal PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/metal" PRIVATE "${GLC_MTL_GEN_DIR}")
  target_compile_options(glc_uni_metal PRIVATE -O3 -std=c++17 -fobjc-arc -Wall -Wextra -Werror)
  target_link_libraries(glc_uni_metal PUBLIC "-framework Metal" "-framework Foundation")
  add_executable(glc_uni_metal_parity_test metal/tests/test_metal_parity.c)
  target_link_libraries(glc_uni_metal_parity_test PRIVATE glc_uni_metal)
endif()
