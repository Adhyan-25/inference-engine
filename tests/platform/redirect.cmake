configure_file("${CMAKE_CURRENT_LIST_DIR}/mixed.bin" input.txt COPYONLY)
file(READ input.txt actual HEX)
if(NOT actual STREQUAL "610d0ae6b189e5ad970ac3a90a")
  message(FATAL_ERROR "Mixed UTF-8 fixture changed: ${actual}")
endif()
execute_process(COMMAND "${ECHO}" INPUT_FILE input.txt OUTPUT_FILE output.txt
  COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files input.txt output.txt
  COMMAND_ERROR_IS_FATAL ANY)
