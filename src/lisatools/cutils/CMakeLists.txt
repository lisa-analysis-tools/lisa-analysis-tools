# =============================
# ==== BACKEND COMPILATION ====
# =============================

# TODO: how can we avoid moving source and header files in this directory ?

# In the project root CMakeLists.txt, we defined a "lisaanalysistools" interface
# target with properties WITH_CPU and WITH_GPU defining whether the CPU and a
# GPU backend need to be compiled. Let's retrieve these information here:
get_target_property(LISATOOLS_WITH_CPU lisaanalysistools WITH_CPU)
get_target_property(LISATOOLS_WITH_GPU lisaanalysistools WITH_GPU)

# Adapter to let inplace editable install work: the compiled backend will be
# placed into the source-tree in the 'src' directory:
# TODO: is this needed ?
if(SKBUILD_STATE STREQUAL "editable")
  set(BACKEND_BASE_OUTPUT_DIRECTORY "${lisaanalysistools_BINARY_DIR}/src")
else()
  set(BACKEND_BASE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endif()


execute_process(
  COMMAND "${PYTHON_EXECUTABLE}" -c "if True:
    import gpubackendtools
    print(gpubackendtools.__file__.split('__init__.py')[0] + 'cutils')"
  OUTPUT_VARIABLE GBT_CUTILS
  OUTPUT_STRIP_TRAILING_WHITESPACE)

set(GBT_CMAKE_TOOLS "${GBT_CUTILS}/cmake_functions.cmake")

# Check if the file exists
if(EXISTS "${GBT_CMAKE_TOOLS}")
    message("INFO: ${GBT_CMAKE_TOOLS} exists.")
else()
    message(FATAL_ERROR "${GBT_CMAKE_TOOLS} not found.")
    # Handle the case where the file is missing
endif()

include(${GBT_CMAKE_TOOLS})
set(HERE_CUDA_ARCH ${LISATOOLS_CUDA_ARCH})

# * * * * * * * * * * * * * * * * * * * *
# * * Definition of compiled backends * *
# * * * * * * * * * * * * * * * * * * * *

# ----------------
# --- utils ---
# ----------------

# I. Process pycppdetector.pyx into a C++ file

if(EXISTS "${GBT_CUTILS}/gbt_global.h")
    message("INFO: ${GBT_CUTILS}/gbt_global.h exists.")
else()
    message(FATAL_ERROR "${GBT_CUTILS}/gbt_global.h not found.")
    # Handle the case where the file is missing
endif()

# II. Declare the CPU backend
if(LISATOOLS_WITH_CPU)
  add_custom_command(
    OUTPUT "Detector.cxx"
    COMMENT "Copy Detector.cu to Detector.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/Detector.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/Detector.cxx"
    DEPENDS "Detector.cu"
    VERBATIM
    )

  # Copy PSD.cu to PSD.cxx for CPU build
  add_custom_command(
    OUTPUT "PSD.cxx"
    COMMENT "Copy PSD.cu to PSD.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/PSD.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/PSD.cxx"
    DEPENDS "PSD.cu"
    VERBATIM
    )

  # Phase 3E: copy LISAResponse.cu to LISAResponse.cxx for CPU build
  add_custom_command(
    OUTPUT "LISAResponse.cxx"
    COMMENT "Copy LISAResponse.cu to LISAResponse.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/LISAResponse.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/LISAResponse.cxx"
    DEPENDS "LISAResponse.cu"
    VERBATIM
    )

  # Phase 3L.5: copy lat_tdi_on_the_fly.cu to .cxx for CPU build.
  add_custom_command(
    OUTPUT "lat_tdi_on_the_fly.cxx"
    COMMENT "Copy lat_tdi_on_the_fly.cu to lat_tdi_on_the_fly.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/lat_tdi_on_the_fly.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/lat_tdi_on_the_fly.cxx"
    DEPENDS "lat_tdi_on_the_fly.cu"
    VERBATIM
    )

  # Phase 3L.6: copy lat_spline_tdi_waveform.cu to .cxx for CPU build.
  add_custom_command(
    OUTPUT "lat_spline_tdi_waveform.cxx"
    COMMENT "Copy lat_spline_tdi_waveform.cu to lat_spline_tdi_waveform.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/lat_spline_tdi_waveform.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/lat_spline_tdi_waveform.cxx"
    DEPENDS "lat_spline_tdi_waveform.cu"
    VERBATIM
    )

  # stft_tof merge: copy galactic_response.cu to .cxx for CPU build.
  add_custom_command(
    OUTPUT "galactic_response.cxx"
    COMMENT "Copy galactic_response.cu to galactic_response.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/galactic_response.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/galactic_response.cxx"
    DEPENDS "galactic_response.cu"
    VERBATIM
    )

  # stft_tof merge: copy domains.cu to domains.cxx for CPU build.
  add_custom_command(
    OUTPUT "domains.cxx"
    COMMENT "Copy domains.cu to domains.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/domains.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/domains.cxx"
    DEPENDS "domains.cu"
    VERBATIM
    )

  # GB block memory, step 4: the STFT cross terms (LAT only, not in the downstream source list).
  add_custom_command(
    OUTPUT "stft_cross_terms.cxx"
    COMMENT "Copy stft_cross_terms.cu to stft_cross_terms.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/stft_cross_terms.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/stft_cross_terms.cxx"
    DEPENDS "stft_cross_terms.cu"
    VERBATIM
    )

  # Multi-component STFT track accumulator (LAT only, not in the downstream source list).
  add_custom_command(
    OUTPUT "lat_stft_track_sum.cxx"
    COMMENT "Copy lat_stft_track_sum.cu to lat_stft_track_sum.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/lat_stft_track_sum.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/lat_stft_track_sum.cxx"
    DEPENDS "lat_stft_track_sum.cu"
    VERBATIM
    )

  # EMRI mode sum of the exact-fill path (LAT only, not in the downstream source list).
  add_custom_command(
    OUTPUT "lat_emri_mode_sum.cxx"
    COMMENT "Copy lat_emri_mode_sum.cu to lat_emri_mode_sum.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/lat_emri_mode_sum.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/lat_emri_mode_sum.cxx"
    DEPENDS "lat_emri_mode_sum.cu"
    VERBATIM
    )

  add_custom_command(
    OUTPUT "lat_mbh_hermite.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/lat_mbh_hermite.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/lat_mbh_hermite.cxx"
    DEPENDS "lat_mbh_hermite.cu"
    VERBATIM
    )

  add_custom_command(
    OUTPUT "lat_reftemplate.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/lat_reftemplate.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/lat_reftemplate.cxx"
    DEPENDS "lat_reftemplate.cu"
    VERBATIM
    )

  add_custom_command(
    OUTPUT "lat_ragged_tdi.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/lat_ragged_tdi.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/lat_ragged_tdi.cxx"
    DEPENDS "lat_ragged_tdi.cu"
    VERBATIM
    )

  add_custom_command(
    OUTPUT "lat_direct_family.cxx"
    COMMENT "Copy lat_direct_family.cu to lat_direct_family.cxx"
    COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/lat_direct_family.cu"
            "${CMAKE_CURRENT_BINARY_DIR}/lat_direct_family.cxx"
    DEPENDS "lat_direct_family.cu"
    VERBATIM
    )

  # Phase 3E adds LISAResponse.cxx to the detector static library so all
  # LISA-side C++ symbols live in one .so per backend wheel.
  # Phase 3L.5+3L.6 add lat_tdi_on_the_fly.cxx + lat_spline_tdi_waveform.cxx
  # so the virtual-method vtables/typeinfo for LISATDIonTheFly +
  # FDSpline/TDSpline classes are emitted into LAT's own .so (LAT is the
  # nanobind registrant; downstream wheels recompile the same .cu
  # files into their own .so under the per-backend alias).
  # stft_tof merge adds galactic_response.cxx + domains.cxx (XYZ sensitivity
  # matrix backend + STFT/FD domain likelihood kernels).
  add_library(lisaanalysistools_cpu_detector_static STATIC Detector.cxx PSD.cxx LISAResponse.cxx lat_tdi_on_the_fly.cxx lat_spline_tdi_waveform.cxx galactic_response.cxx domains.cxx stft_cross_terms.cxx lat_stft_track_sum.cxx lat_emri_mode_sum.cxx lat_mbh_hermite.cxx lat_reftemplate.cxx lat_ragged_tdi.cxx lat_direct_family.cxx)
  apply_cpu_backend_common_options(detector lisatools lisaanalysistools true)
  target_include_directories(lisaanalysistools_cpu_detector_static PUBLIC ${GBT_CUTILS})

  target_sources(lisaanalysistools_cpu_detector_static PUBLIC FILE_SET HEADERS FILES
                                        Detector.hpp  PSD.hpp  LISAResponse.hh domains.hpp galactic_response.hpp stft_cross_terms.hpp lat_stft_track_sum.hh lat_emri_mode_sum.hh lat_mbh_hermite.hh lat_reftemplate.hh lat_ragged_tdi.hh lat_direct_family.hh)

  # Phase 3E adds binding_flr.cxx to the nanobind module so response_part(m)
  # is linked in alongside detector_part(m). (binding.cxx renamed to
  # binding_detector.cxx at the 2026-06 stft_tof merge.)
  nanobind_add_module(lisaanalysistools_cpu_pycppdetector binding_detector.cxx binding_flr.cxx binding_mbh_hermite.cxx binding_reftemplate.cxx binding_ragged_tdi.cxx binding_direct_family.cxx)
  apply_cpu_backend_common_options(pycppdetector lisatools lisaanalysistools false)
  target_link_libraries(lisaanalysistools_cpu_pycppdetector PRIVATE lisaanalysistools_cpu_detector_static)
  target_include_directories(lisaanalysistools_cpu_pycppdetector PUBLIC ${GBT_CUTILS})
  target_sources(lisaanalysistools_cpu_pycppdetector PUBLIC FILE_SET HEADERS FILES
                                      binding_detector.hpp  binding_flr.hpp  binding_domains.hpp)
endif()

# III. Declare the GPU backend
if(LISATOOLS_WITH_GPU)
  # Phase 3E adds LISAResponse.cu to the GPU sources.
  # Phase 3L.5+3L.6 add lat_tdi_on_the_fly.cu + lat_spline_tdi_waveform.cu
  # so LAT's GPU .so emits the typeinfo / vtable for LISATDIonTheFly +
  # FDSpline/TDSpline (LAT is the nanobind registrant).
  # stft_tof merge adds galactic_response.cu + domains.cu (XYZ sensitivity
  # matrix backend + STFT/FD domain likelihood kernels).
  # GB block tempering: adds stft_cross_terms.cu (LAT only).
  add_library(lisaanalysistools_gpu_detector_gpu_static STATIC Detector.cu PSD.cu LISAResponse.cu lat_tdi_on_the_fly.cu lat_spline_tdi_waveform.cu galactic_response.cu domains.cu stft_cross_terms.cu lat_stft_track_sum.cu lat_emri_mode_sum.cu lat_mbh_hermite.cu lat_reftemplate.cu lat_ragged_tdi.cu lat_direct_family.cu)
  apply_gpu_backend_common_options(detector_gpu lisatools lisaanalysistools true)
  target_include_directories(lisaanalysistools_gpu_detector_gpu_static PUBLIC ${GBT_CUTILS})
  target_include_directories(lisaanalysistools_gpu_detector_gpu_static SYSTEM PUBLIC ${CUDAToolkit_INCLUDE_DIRS})

  target_sources(lisaanalysistools_gpu_detector_gpu_static PUBLIC FILE_SET HEADERS FILES
                                        Detector.hpp PSD.hpp LISAResponse.hh domains.hpp galactic_response.hpp stft_cross_terms.hpp lat_stft_track_sum.hh lat_emri_mode_sum.hh lat_mbh_hermite.hh lat_reftemplate.hh lat_ragged_tdi.hh lat_direct_family.hh)

  nanobind_add_module(lisaanalysistools_gpu_pycppdetector binding_detector.cxx binding_flr.cxx binding_mbh_hermite.cxx binding_reftemplate.cxx binding_ragged_tdi.cxx binding_direct_family.cxx)
  apply_gpu_backend_common_options(pycppdetector lisatools lisaanalysistools false)
  target_link_libraries(lisaanalysistools_gpu_pycppdetector PRIVATE lisaanalysistools_gpu_detector_gpu_static)

  target_include_directories(lisaanalysistools_gpu_pycppdetector PUBLIC ${GBT_CUTILS})
  target_sources(lisaanalysistools_gpu_pycppdetector PUBLIC FILE_SET HEADERS FILES
                                      binding_detector.hpp  binding_flr.hpp  binding_domains.hpp)

endif()

# Generate lisatools_sources.cmake for downstream packages.
# 2026-06 domains consolidation: wdm_settings.hh / wdm_domain.hh /
# fd_domain.hh are now deprecated #include shims onto domains.hpp (listed so
# downstream installs keep the lisa-on-gpu-era include paths working);
# binding_domains.hpp carries the STFT/FD domain wrap classes.
set(LISATOOLS_CU_SOURCE_NAMES "Detector.cu" "PSD.cu" "domains.cu" "galactic_response.cu")
set(LISATOOLS_HEADER_NAMES "Detector.hpp" "PSD.hpp" "domains.hpp" "binding_detector.hpp" "binding_domains.hpp" "galactic_response.hpp" "wdm_settings.hh" "wdm_domain.hh" "fd_domain.hh")

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/lisatools_sources.cmake.in"
    "${CMAKE_CURRENT_SOURCE_DIR}/lisatools_sources.cmake"
    @ONLY
)
