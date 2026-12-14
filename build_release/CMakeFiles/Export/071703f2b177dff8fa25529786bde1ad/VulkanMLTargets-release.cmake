#----------------------------------------------------------------
# Generated CMake target import file for configuration "Release".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "VulkanML::vulkanml_core" for configuration "Release"
set_property(TARGET VulkanML::vulkanml_core APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(VulkanML::vulkanml_core PROPERTIES
  IMPORTED_IMPLIB_RELEASE "${_IMPORT_PREFIX}/lib/libvulkanml_core.dll.a"
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/bin/vulkanml_core.dll"
  )

list(APPEND _cmake_import_check_targets VulkanML::vulkanml_core )
list(APPEND _cmake_import_check_files_for_VulkanML::vulkanml_core "${_IMPORT_PREFIX}/lib/libvulkanml_core.dll.a" "${_IMPORT_PREFIX}/bin/vulkanml_core.dll" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
