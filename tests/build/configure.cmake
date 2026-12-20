# Run with cmake -P tests/build/configure.cmake from the repository root.
# Use this Windows developer profile with the locked compiler on PATH.
cmake_minimum_required(VERSION 3.25)
function(expect_rejection message_pattern)
  execute_process(COMMAND "${CMAKE_COMMAND}" --fresh --preset windows-llvm
    -B build/rejection ${ARGN} RESULT_VARIABLE result
    OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(result EQUAL 0 OR NOT "${output}${error}" MATCHES "${message_pattern}")
    message(FATAL_ERROR "Expected '${message_pattern}' from ${ARGN}\n${output}\n${error}")
  endif()
  message(STATUS "Rejected ${ARGN}")
endfunction()
expect_rejection("missing-toolchain-123" -DCMAKE_CXX_COMPILER=missing-toolchain-123)
expect_rejection("Nonportable CPU flags" -DCMAKE_CXX_FLAGS=-march=native)
expect_rejection("separate native build" -DENGINE_HOST_TOOLS=ON -DCMAKE_SYSTEM_NAME=Windows)
execute_process(COMMAND "${CMAKE_COMMAND}" --fresh --preset windows-llvm
  -B build/cross -DCMAKE_SYSTEM_NAME=Windows COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --build build/cross
  COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir build/cross -N
  OUTPUT_VARIABLE listing COMMAND_ERROR_IS_FATAL ANY)
if(NOT listing MATCHES "Total Tests: 0")
  message(FATAL_ERROR "Cross build registered native tests\n${listing}")
endif()
message(STATUS "Cross configuration builds without running any target tests")
