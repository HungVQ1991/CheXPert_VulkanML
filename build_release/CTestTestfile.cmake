# CMake generated Testfile for 
# Source directory: D:/Not Python Projects/CheXpert
# Build directory: D:/Not Python Projects/CheXpert/build_release
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[cpu_core]=] "D:/Not Python Projects/CheXpert/build_release/bin/test.exe" "--suite" "cpu_core")
set_tests_properties([=[cpu_core]=] PROPERTIES  WORKING_DIRECTORY "D:/Not Python Projects/CheXpert" _BACKTRACE_TRIPLES "D:/Not Python Projects/CheXpert/CMakeLists.txt;299;add_test;D:/Not Python Projects/CheXpert/CMakeLists.txt;0;")
add_test([=[gpu_core]=] "D:/Not Python Projects/CheXpert/build_release/bin/test.exe" "--suite" "gpu_core")
set_tests_properties([=[gpu_core]=] PROPERTIES  WORKING_DIRECTORY "D:/Not Python Projects/CheXpert" _BACKTRACE_TRIPLES "D:/Not Python Projects/CheXpert/CMakeLists.txt;299;add_test;D:/Not Python Projects/CheXpert/CMakeLists.txt;0;")
add_test([=[engine_systems]=] "D:/Not Python Projects/CheXpert/build_release/bin/test.exe" "--suite" "engine_systems")
set_tests_properties([=[engine_systems]=] PROPERTIES  WORKING_DIRECTORY "D:/Not Python Projects/CheXpert" _BACKTRACE_TRIPLES "D:/Not Python Projects/CheXpert/CMakeLists.txt;299;add_test;D:/Not Python Projects/CheXpert/CMakeLists.txt;0;")
add_test([=[vision_seg]=] "D:/Not Python Projects/CheXpert/build_release/bin/test.exe" "--suite" "vision_seg")
set_tests_properties([=[vision_seg]=] PROPERTIES  WORKING_DIRECTORY "D:/Not Python Projects/CheXpert" _BACKTRACE_TRIPLES "D:/Not Python Projects/CheXpert/CMakeLists.txt;299;add_test;D:/Not Python Projects/CheXpert/CMakeLists.txt;0;")
add_test([=[heavy_unet]=] "D:/Not Python Projects/CheXpert/build_release/bin/test.exe" "--suite" "heavy_unet")
set_tests_properties([=[heavy_unet]=] PROPERTIES  LABELS "heavy" WORKING_DIRECTORY "D:/Not Python Projects/CheXpert" _BACKTRACE_TRIPLES "D:/Not Python Projects/CheXpert/CMakeLists.txt;299;add_test;D:/Not Python Projects/CheXpert/CMakeLists.txt;0;")
add_test([=[regressions_w2_w5]=] "D:/Not Python Projects/CheXpert/build_release/bin/test.exe" "--suite" "regressions_w2_w5")
set_tests_properties([=[regressions_w2_w5]=] PROPERTIES  WORKING_DIRECTORY "D:/Not Python Projects/CheXpert" _BACKTRACE_TRIPLES "D:/Not Python Projects/CheXpert/CMakeLists.txt;299;add_test;D:/Not Python Projects/CheXpert/CMakeLists.txt;0;")
add_test([=[regressions_w6_w7]=] "D:/Not Python Projects/CheXpert/build_release/bin/test.exe" "--suite" "regressions_w6_w7")
set_tests_properties([=[regressions_w6_w7]=] PROPERTIES  WORKING_DIRECTORY "D:/Not Python Projects/CheXpert" _BACKTRACE_TRIPLES "D:/Not Python Projects/CheXpert/CMakeLists.txt;299;add_test;D:/Not Python Projects/CheXpert/CMakeLists.txt;0;")
add_test([=[perf_phases]=] "D:/Not Python Projects/CheXpert/build_release/bin/test.exe" "--suite" "perf_phases")
set_tests_properties([=[perf_phases]=] PROPERTIES  WORKING_DIRECTORY "D:/Not Python Projects/CheXpert" _BACKTRACE_TRIPLES "D:/Not Python Projects/CheXpert/CMakeLists.txt;299;add_test;D:/Not Python Projects/CheXpert/CMakeLists.txt;0;")
add_test([=[dx_infra]=] "D:/Not Python Projects/CheXpert/build_release/bin/test.exe" "--suite" "dx_infra")
set_tests_properties([=[dx_infra]=] PROPERTIES  WORKING_DIRECTORY "D:/Not Python Projects/CheXpert" _BACKTRACE_TRIPLES "D:/Not Python Projects/CheXpert/CMakeLists.txt;299;add_test;D:/Not Python Projects/CheXpert/CMakeLists.txt;0;")
