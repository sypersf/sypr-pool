cmake_minimum_required(VERSION 3.16)
project(sypr_pool VERSION 1.0.0 LANGUAGES CXX)

add_library(sypr_pool INTERFACE)
add_library(sypr::pool ALIAS sypr_pool)

target_include_directories(sypr_pool INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(sypr_pool INTERFACE cxx_std_17)

find_package(Threads REQUIRED)
target_link_libraries(sypr_pool INTERFACE Threads::Threads)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    option(SYPR_POOL_BUILD_TESTS "Build sypr_pool unit and stress tests" ON)
    option(SYPR_POOL_BUILD_EXAMPLES "Build sypr_pool audio alg integration demo" ON)

    if(SYPR_POOL_BUILD_TESTS)
        enable_testing()
        add_executable(sypr_pool_tests tests/test_tensor_pool.cpp)
        target_link_libraries(sypr_pool_tests PRIVATE sypr::pool)
        target_compile_definitions(sypr_pool_tests PRIVATE SYPR_POOL_DEBUG_COUNTERS)
        if(MSVC)
            target_compile_options(sypr_pool_tests PRIVATE /W4 /WX)
        else()
            target_compile_options(sypr_pool_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
        endif()
        add_test(NAME sypr_pool_tests COMMAND sypr_pool_tests)
    endif()

    if(SYPR_POOL_BUILD_EXAMPLES)
        add_executable(audio_alg_demo examples/audio_alg_demo.cpp)
        target_link_libraries(audio_alg_demo PRIVATE sypr::pool)
        if(MSVC)
            target_compile_options(audio_alg_demo PRIVATE /W4 /WX)
        else()
            target_compile_options(audio_alg_demo PRIVATE -Wall -Wextra -Wpedantic -Werror)
        endif()
    endif()
endif()
