cmake_minimum_required(VERSION 3.25)
project(inference_text_probe LANGUAGES CXX)
if(CMAKE_CROSSCOMPILING OR NOT WIN32 OR NOT MINGW)
  message(FATAL_ERROR "Text probe requires native Windows x64 LLVM-MinGW")
endif()
get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
include("${root}/cmake/Portable.cmake")
file(READ "${root}/dependencies.lock.json" lock)
string(JSON version GET "${lock}" clang)
execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -dumpmachine
  OUTPUT_VARIABLE triple OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR
   NOT CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL version OR
   NOT triple STREQUAL "x86_64-w64-windows-gnu")
  message(FATAL_ERROR "Expected locked x64 Clang ${version}")
endif()

set(adapter "${root}/adapters/tokenizer")
find_program(CARGO cargo REQUIRED)
set(archive "${CMAKE_CURRENT_BINARY_DIR}/cargo/release/libinference_tokenizer.a")
add_custom_target(rust-codec
  COMMAND "${CARGO}" build --release --frozen --target-dir "${CMAKE_CURRENT_BINARY_DIR}/cargo"
  BYPRODUCTS "${archive}"
  WORKING_DIRECTORY "${adapter}" VERBATIM)
add_library(text-codec INTERFACE)
add_dependencies(text-codec rust-codec)
target_include_directories(text-codec INTERFACE "${adapter}" "${root}/src")
target_link_libraries(text-codec INTERFACE engine_portable "${archive}"
  userenv ws2_32 ntdll bcrypt dbghelp)
target_compile_options(text-codec INTERFACE "-ffile-prefix-map=${root}=.")
add_executable(text-consumer "${root}/tests/build/text_consumer.cpp")
target_link_libraries(text-consumer PRIVATE text-codec)
install(TARGETS text-consumer RUNTIME DESTINATION bin)
install(FILES mini.json DESTINATION bin)
install(FILES "${root}/include/inference/session.hpp" "${root}/include/inference/events.hpp"
        DESTINATION include/inference)
add_executable(engine-diagnostic "${root}/apps/diagnostic/main.cpp")
target_include_directories(engine-diagnostic PRIVATE "${root}/src")
target_compile_options(engine-diagnostic PRIVATE "-ffile-prefix-map=${root}=.")
target_link_libraries(engine-diagnostic PRIVATE engine_portable)
install(TARGETS engine-diagnostic RUNTIME DESTINATION bin)
enable_testing()
add_executable(output-policy "${root}/tests/api/policy.cpp")
target_include_directories(output-policy PRIVATE "${root}/include")
target_link_libraries(output-policy PRIVATE text-codec)
add_test(NAME output-policy COMMAND output-policy)
set_tests_properties(output-policy PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME miniature COMMAND text-consumer)
set_tests_properties(miniature PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

option(ENGINE_REAL_TEXT "Run the local pinned Qwen prompt checks" OFF)
if(ENGINE_REAL_TEXT)
  find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
  add_executable(prompt-check "${root}/tests/text/prompt.cpp")
  target_link_libraries(prompt-check PRIVATE text-codec)
  add_test(NAME qwen-text COMMAND Python3::Interpreter -B
    "${root}/tests/text/check.py" $<TARGET_FILE:prompt-check>)
endif()
