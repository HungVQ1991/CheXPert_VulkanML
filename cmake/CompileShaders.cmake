file(MAKE_DIRECTORY "${SPV_DIR}")

file(GLOB COMP_FILES "${COMP_DIR}/*.comp")
list(SORT COMP_FILES)

set(compiled_count 0)
set(skipped_count 0)
set(expected_spv_names "")

foreach(comp_file IN LISTS COMP_FILES)
    get_filename_component(shader_stem "${comp_file}" NAME_WE)
    set(spv_file "${SPV_DIR}/${shader_stem}.spv")
    list(APPEND expected_spv_names "${shader_stem}.spv")
    if(NOT EXISTS "${spv_file}" OR "${comp_file}" IS_NEWER_THAN "${spv_file}")
        execute_process(
            COMMAND "${GLSLC}" --target-env=vulkan1.3 -O "${comp_file}" -o "${spv_file}"
            RESULT_VARIABLE rc
            ERROR_VARIABLE err
        )
        if(NOT rc EQUAL 0)
            message(FATAL_ERROR "glslc failed for ${shader_stem}.comp: ${err}")
        endif()
        math(EXPR compiled_count "${compiled_count} + 1")
    else()
        math(EXPR skipped_count "${skipped_count} + 1")
    endif()

    file(STRINGS "${comp_file}" use_fp16_matches REGEX "USE_FP16")
    if(use_fp16_matches AND NOT EXISTS "${COMP_DIR}/${shader_stem}_fp16.comp")
        set(fp16_spv_file "${SPV_DIR}/${shader_stem}_fp16.spv")
        list(APPEND expected_spv_names "${shader_stem}_fp16.spv")
        if(NOT EXISTS "${fp16_spv_file}" OR "${comp_file}" IS_NEWER_THAN "${fp16_spv_file}")
            execute_process(
                COMMAND "${GLSLC}" --target-env=vulkan1.3 -O -DUSE_FP16 "${comp_file}" -o "${fp16_spv_file}"
                RESULT_VARIABLE rc_fp16
                ERROR_VARIABLE err_fp16
            )
            if(NOT rc_fp16 EQUAL 0)
                message(FATAL_ERROR "glslc -DUSE_FP16 failed for ${shader_stem}.comp: ${err_fp16}")
            endif()
            math(EXPR compiled_count "${compiled_count} + 1")
        else()
            math(EXPR skipped_count "${skipped_count} + 1")
        endif()
    endif()
endforeach()

file(GLOB existing_spv_files "${SPV_DIR}/*.spv")
foreach(existing_spv IN LISTS existing_spv_files)
    get_filename_component(existing_spv_name "${existing_spv}" NAME)
    list(FIND expected_spv_names "${existing_spv_name}" found_idx)
    if(found_idx EQUAL -1)
        file(REMOVE "${existing_spv}")
    endif()
endforeach()

message(STATUS "[VulkanML] Shaders: ${compiled_count} compiled, ${skipped_count} up-to-date")
file(WRITE "${STAMP_FILE}" "ok\n")
