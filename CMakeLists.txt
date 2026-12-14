# Oldest CMake version this file works with (3.25 is needed for presets later)
cmake_minimum_required(VERSION 3.25)

# Project name, version, and language (CXX = C++)
project(rtvm VERSION 0.3.0 LANGUAGES CXX)

# ---- Dependencies (installed by vcpkg from vcpkg.json) ----
find_package(Eigen3 CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
find_package(OpenCV CONFIG REQUIRED)
find_package(Ceres CONFIG REQUIRED)

# ---- ONNX Runtime (official prebuilt binaries, downloaded at configure time) ----
# Taken from Microsoft's NuGet package, which holds the Linux, macOS and Windows
# builds in one file. (The GitHub release downloads stopped working in Nov 2026.)
set(ORT_VERSION "1.31.1")
set(ORT_SHA256  "6871ccbc97f3d5bdb4095a1dcec33aa78d56f6ed8de5980ef5fa1d9f2e7c679a")
set(ORT_URL "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ORT_VERSION}/microsoft.ml.onnxruntime.${ORT_VERSION}.nupkg")
set(ORT_DIR "${CMAKE_BINARY_DIR}/_deps/onnxruntime-${ORT_VERSION}")

if(NOT EXISTS "${ORT_DIR}/.done")
    message(STATUS "Downloading ONNX Runtime ${ORT_VERSION} (~160 MB)")
    file(DOWNLOAD "${ORT_URL}" "${ORT_DIR}.nupkg"
         EXPECTED_HASH SHA256=${ORT_SHA256} SHOW_PROGRESS)
    file(ARCHIVE_EXTRACT INPUT "${ORT_DIR}.nupkg" DESTINATION "${ORT_DIR}"
         PATTERNS "build/native/include/*" "runtimes/linux-x64/*" "runtimes/linux-arm64/*"
                  "runtimes/osx-arm64/*" "runtimes/win-x64/*")
    file(REMOVE "${ORT_DIR}.nupkg")
    file(TOUCH "${ORT_DIR}/.done")
endif()

if(APPLE)
    set(ORT_LIB_DIR "${ORT_DIR}/runtimes/osx-arm64/native")
elseif(WIN32)
    set(ORT_LIB_DIR "${ORT_DIR}/runtimes/win-x64/native")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    # ARM Linux: e.g. Docker on Apple Silicon builds linux/arm64.
    set(ORT_LIB_DIR "${ORT_DIR}/runtimes/linux-arm64/native")
else()
    set(ORT_LIB_DIR "${ORT_DIR}/runtimes/linux-x64/native")
endif()

add_library(onnxruntime::onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime::onnxruntime PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${ORT_DIR}/build/native/include")
if(WIN32)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
        IMPORTED_LOCATION "${ORT_LIB_DIR}/onnxruntime.dll"
        IMPORTED_IMPLIB   "${ORT_LIB_DIR}/onnxruntime.lib")
else()
    # The library calls itself libonnxruntime.1.dylib / libonnxruntime.so.1, so our
    # programs look for that file name when they start. NuGet ships only the plain
    # name, so make a copy with the name they look for.
    if(APPLE)
        set(ORT_PLAIN "libonnxruntime.dylib")
        set(ORT_SONAME "libonnxruntime.1.dylib")
    else()
        set(ORT_PLAIN "libonnxruntime.so")
        set(ORT_SONAME "libonnxruntime.so.1")
    endif()
    if(NOT EXISTS "${ORT_LIB_DIR}/${ORT_SONAME}")
        file(COPY_FILE "${ORT_LIB_DIR}/${ORT_PLAIN}" "${ORT_LIB_DIR}/${ORT_SONAME}")
    endif()
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
        IMPORTED_LOCATION "${ORT_LIB_DIR}/${ORT_SONAME}")
endif()

# DBoW2's own CMake config is outdated (no target, release library only), so define
# a proper imported target: headers + the release and debug builds of the library.
set(RTVM_VCPKG_DIR "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}")
find_path(DBOW2_INCLUDE_DIR DBoW2/TemplatedVocabulary.h
          PATHS "${RTVM_VCPKG_DIR}/include" NO_DEFAULT_PATH REQUIRED)
find_library(DBOW2_LIBRARY_RELEASE DBoW2
             PATHS "${RTVM_VCPKG_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(DBOW2_LIBRARY_DEBUG DBoW2
             PATHS "${RTVM_VCPKG_DIR}/debug/lib" NO_DEFAULT_PATH)

add_library(DBoW2::DBoW2 UNKNOWN IMPORTED)
set_target_properties(DBoW2::DBoW2 PROPERTIES
    IMPORTED_LOCATION "${DBOW2_LIBRARY_RELEASE}"
    INTERFACE_INCLUDE_DIRECTORIES "${DBOW2_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES "${OpenCV_LIBS}")
if(DBOW2_LIBRARY_DEBUG)
    set_target_properties(DBoW2::DBoW2 PROPERTIES
        IMPORTED_LOCATION_DEBUG "${DBOW2_LIBRARY_DEBUG}")
endif()

# Use C++17 for the whole project, and fail if the compiler can't do it
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)   # plain standard C++, no compiler-specific extras

# Write compile_commands.json so VS Code understands the project
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Ceres -> glog -> gflags puts the same static library on the link line more than once.
# That's harmless, but Apple's linker (Xcode 15+) warns about it, so silence that warning.
if(APPLE)
    include(CheckLinkerFlag)
    check_linker_flag(CXX "-Wl,-no_warn_duplicate_libraries" RTVM_HAS_NO_WARN_DUP_LIBS)
    if(RTVM_HAS_NO_WARN_DUP_LIBS)
        add_link_options(-Wl,-no_warn_duplicate_libraries)
    endif()
endif()

# ---- Library: the reusable SLAM code ----
add_library(rtvm_core
    src/version.cpp
    src/camera.cpp
    src/pose.cpp
    src/tum_dataset.cpp
    src/depth_source.cpp
    src/features.cpp
    src/motion.cpp
    src/visual_odometry.cpp
    src/local_map.cpp
    src/dense.cpp
    src/pose_graph.cpp
    src/loop_detector.cpp
    src/vocabulary.cpp
    src/bundle_adjustment.cpp
    src/segmentation.cpp
    src/mapping.cpp
    src/gravity.cpp
    src/occupancy_grid.cpp
    src/walls.cpp
    src/planning.cpp
)

# find the version
target_compile_definitions(rtvm_core PRIVATE RTVM_VERSION="${PROJECT_VERSION}")

# Anyone using rtvm_core can #include "rtvm/..." from the include/ folder
target_include_directories(rtvm_core PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

# ---- Links ----
# PUBLIC: our headers use these types, so users of rtvm_core need them too.
# PRIVATE: used only inside our .cpp files.
target_link_libraries(rtvm_core
    PUBLIC  Eigen3::Eigen ${OpenCV_LIBS} Ceres::ceres DBoW2::DBoW2
    PRIVATE yaml-cpp::yaml-cpp onnxruntime::onnxruntime
)

# ---- App: run visual odometry over a TUM sequence (writes output/trajectory.txt) ----
add_executable(rtvm_run_vo apps/run_vo.cpp)
target_link_libraries(rtvm_run_vo PRIVATE rtvm_core rtvm_warnings rtvm_sanitizers)

# ---- Tool: train an ORB vocabulary from TUM sequences (writes e.g. models/orb_vocab.yml.gz) ----
add_executable(rtvm_train_vocab apps/train_vocab.cpp)
target_link_libraries(rtvm_train_vocab PRIVATE rtvm_core rtvm_warnings rtvm_sanitizers)

# ---- Tool: convert a vocabulary between formats (e.g. YAML -> fast-loading .bin) ----
add_executable(rtvm_convert_vocab apps/convert_vocab.cpp)
target_link_libraries(rtvm_convert_vocab PRIVATE rtvm_core rtvm_warnings rtvm_sanitizers)

# ---- Tool: measure the segmentation model's speed (writes output/person_mask_cpp.png) ----
add_executable(rtvm_segment_demo apps/segment_demo.cpp)
target_link_libraries(rtvm_segment_demo PRIVATE rtvm_core rtvm_warnings rtvm_sanitizers)

# ---- Tool: export a TUM sequence as a colored point cloud (writes output/room_cloud.ply) ----
add_executable(rtvm_export_cloud apps/export_cloud.cpp)
target_link_libraries(rtvm_export_cloud PRIVATE rtvm_core rtvm_warnings rtvm_sanitizers)

# ---- Optional: Rerun visualization (OFF by default, so CI and the core library don't change) ----
option(RTVM_WITH_RERUN "Build Rerun visualization" OFF)

if(RTVM_WITH_RERUN)
    include(FetchContent)
    FetchContent_Declare(rerun_sdk
        URL https://github.com/rerun-io/rerun/releases/download/0.44.0/rerun_cpp_sdk.zip
        URL_HASH SHA256=3371937e631b25b69af732672994d5a3f1d7d4e352c67dbc22b95f1feae2c6ab
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SYSTEM)   # treat Rerun's headers like system headers: no warnings from them
    # The SDK builds Arrow as a separate project and hands it our toolchain file. With vcpkg's
    # toolchain, Arrow's own vcpkg.json makes vcpkg install Arrow's (old) dependencies, which
    # fails. Arrow's minimal build doesn't need them, so hide the toolchain inside this block.
    block()
        set(CMAKE_TOOLCHAIN_FILE "")
        FetchContent_MakeAvailable(rerun_sdk)
    endblock()

    # run_vo gets the Visualizer and its --viz / --rrd flags (#ifdef RTVM_WITH_RERUN).
    target_sources(rtvm_run_vo PRIVATE apps/visualizer.cpp apps/live_view.cpp)
    target_link_libraries(rtvm_run_vo PRIVATE rerun_sdk)
    target_compile_definitions(rtvm_run_vo PRIVATE RTVM_WITH_RERUN)
    # Rerun's prebuilt library targets a newer macOS (26.5) than our build (26.0), so the
    # linker prints one warning per object file. Harmless here; silence linker warnings.
    if(APPLE)
        target_link_options(rtvm_run_vo PRIVATE -Wl,-w)
    endif()

    # export_cloud gets --rrd: the room map as a Rerun recording.
    target_sources(rtvm_export_cloud PRIVATE apps/map_recorder.cpp)
    target_link_libraries(rtvm_export_cloud PRIVATE rerun_sdk)
    target_compile_definitions(rtvm_export_cloud PRIVATE RTVM_WITH_RERUN)
    if(APPLE)
        target_link_options(rtvm_export_cloud PRIVATE -Wl,-w)
    endif()
endif()

# Windows finds DLLs next to the program, so copy them there after each build.
# All apps share one folder, and the copy runs as part of each link step. Linked in
# parallel, two apps can open the same DLL at once ("permission denied"), so a job pool
# of size 1 links them one at a time. Compiling stays parallel.
if(WIN32)
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS rtvm_link_dlls=1)
    foreach(app rtvm_run_vo rtvm_train_vocab rtvm_convert_vocab rtvm_segment_demo rtvm_export_cloud)
        set_property(TARGET ${app} PROPERTY JOB_POOL_LINK rtvm_link_dlls)
        add_custom_command(TARGET ${app} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_RUNTIME_DLLS:${app}> $<TARGET_FILE_DIR:${app}>
            COMMAND_EXPAND_LISTS)
    endforeach()
endif()

# ---- Compiler warnings ----
# A small "interface" target that holds only settings, no code.
# Any target that links it gets these warning flags.
add_library(rtvm_warnings INTERFACE)
target_compile_options(rtvm_warnings INTERFACE
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
)

target_link_libraries(rtvm_core PRIVATE rtvm_warnings)

# ---- Sanitizers ----
# Catch memory bugs (ASan) and undefined behavior (UBSan) at runtime, in Debug builds.
option(RTVM_SANITIZERS "Enable ASan + UBSan in Debug builds" ON)
# Or find data races between threads (TSan). It can't be combined with ASan (both replace the
# memory allocator), so it has its own preset: cmake --preset tsan. Any build type: TSan slows
# the program 5-15x, so it's usually run optimized (the preset uses RelWithDebInfo).
option(RTVM_TSAN "Build with ThreadSanitizer (instead of ASan + UBSan)" OFF)

add_library(rtvm_sanitizers INTERFACE)
if(RTVM_TSAN AND NOT MSVC)
    target_compile_options(rtvm_sanitizers INTERFACE
        -fsanitize=thread
        -fno-omit-frame-pointer   # gives readable stack traces in race reports
    )
    target_link_options(rtvm_sanitizers INTERFACE
        -fsanitize=thread
    )
elseif(RTVM_SANITIZERS AND NOT MSVC AND CMAKE_BUILD_TYPE STREQUAL "Debug")
    target_compile_options(rtvm_sanitizers INTERFACE
        -fsanitize=address,undefined
        -fno-omit-frame-pointer   # gives readable stack traces in error reports
    )
    target_link_options(rtvm_sanitizers INTERFACE
        -fsanitize=address,undefined
    )
endif()

target_link_libraries(rtvm_core PRIVATE rtvm_sanitizers)

# ---- Unit tests ----
option(RTVM_BUILD_TESTS "Build unit tests" ON)

if(RTVM_BUILD_TESTS)
    enable_testing()

    # Download GoogleTest automatically (first configure only)
    include(FetchContent)
    FetchContent_Declare(googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)  # needed on Windows (MSVC)
    FetchContent_MakeAvailable(googletest)

    add_subdirectory(tests)
endif()