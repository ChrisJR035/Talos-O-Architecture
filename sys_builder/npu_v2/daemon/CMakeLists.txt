cmake_minimum_required(VERSION 3.24)
project(talos_npu_brainstem LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(XRT_LOCAL "$ENV{XILINX_XRT}" CACHE PATH "Path to sovereign xrt_local prefix")
if(NOT XRT_LOCAL)
    get_filename_component(XRT_LOCAL "${CMAKE_CURRENT_SOURCE_DIR}/../../xrt_local" REALPATH)
endif()

set(TALOS_HARDEN_FLAGS
    -O3 -march=znver5 -Wall -Wextra -Werror=return-type -Werror=uninitialized
    -D_FORTIFY_SOURCE=3 -fstack-protector-strong -fstack-clash-protection
    -fcf-protection=full -fPIE
)
set(TALOS_LINK_FLAGS
    -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    list(APPEND TALOS_HARDEN_FLAGS -stdlib=libstdc++ -flto=thin)
    list(APPEND TALOS_LINK_FLAGS -stdlib=libstdc++ -flto=thin -fuse-ld=lld)
endif()

add_executable(talos_npu_daemon talos_npu_daemon.cpp)
target_include_directories(talos_npu_daemon PRIVATE
target_include_directories(talos_npu_daemon PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../cognitive_plane/cortex/kernels")
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${XRT_LOCAL}/include"
)
target_link_directories(talos_npu_daemon PRIVATE "${XRT_LOCAL}/lib64")
target_compile_options(talos_npu_daemon PRIVATE ${TALOS_HARDEN_FLAGS})
target_link_options(talos_npu_daemon PRIVATE
    ${TALOS_LINK_FLAGS}
    "-Wl,--enable-new-dtags"
    "-Wl,-rpath,${XRT_LOCAL}/lib64"
    "-Wl,-rpath,${XRT_LOCAL}/lib"
)
target_link_libraries(talos_npu_daemon PRIVATE xrt_coreutil pthread)

enable_testing()
add_executable(test_npu_daemon_abi test_npu_daemon_abi.cpp)
target_include_directories(test_npu_daemon_abi PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
target_compile_options(test_npu_daemon_abi PRIVATE -O2 -Wall -Wextra -Werror)
target_link_libraries(test_npu_daemon_abi PRIVATE pthread)
add_test(NAME abi_seqlock_maxvote COMMAND test_npu_daemon_abi)
