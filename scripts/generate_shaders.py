#!/usr/bin/env python3

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SHADER_DIR = ROOT_DIR / "compute_shader"
COMP_DIR = SHADER_DIR / "comp"
SPV_DIR = SHADER_DIR / "spv"
DICT_PATH = SHADER_DIR / "shader_dictionary.json"


def find_compiler():
    candidates = [
        shutil.which("glslc"),
    ]
    vulkan_sdk = os.environ.get("VULKAN_SDK", "")
    if vulkan_sdk:
        candidates.append(str(Path(vulkan_sdk) / "Bin" / "glslc.exe"))
        candidates.append(str(Path(vulkan_sdk) / "bin" / "glslc"))
    candidates.append("C:/VulkanSDK/1.4.341.1/Bin/glslc.exe")
    for c in candidates:
        if c and Path(c).is_file():
            return ("glslc", str(c))

    glslang = shutil.which("glslangValidator")
    if glslang:
        return ("glslangValidator", glslang)
    return (None, None)


def audit_and_validate():
    if not DICT_PATH.exists():
        print(f"[ERROR] Shader dictionary not found at {DICT_PATH}")
        return False

    with open(DICT_PATH, "r", encoding="utf-8") as f:
        dictionary = json.load(f)

    print(f"=== Auditing Shader Dictionary ({len(dictionary)} entries) ===")

    op_classes = {}
    errors = []
    warnings = []

    for op_name, meta in dictionary.items():
        op_class = meta.get("op_class", "UNKNOWN")
        op_classes[op_class] = op_classes.get(op_class, 0) + 1
        code = meta.get("code", "")

        pc_matches = [int(m) for m in re.findall(r"\{pc_(\d+)\}", code)]
        if pc_matches:
            max_pc = max(pc_matches)
            expected_pcs = set(range(max_pc + 1))
            actual_pcs = set(pc_matches)
            missing_pcs = expected_pcs - actual_pcs
            if missing_pcs:
                warnings.append(f"[{op_name}] Discontinuous push constants: missing {missing_pcs}")

        in_matches = [int(m) for m in re.findall(r"\{in_(\d+)\}", code)]
        input_count = meta.get("input_count", 0)
        if in_matches and max(in_matches) >= input_count:
            errors.append(f"[{op_name}] Code references {{in_{max(in_matches)}}} but input_count is {input_count}")

        out_matches = [int(m) for m in re.findall(r"\{out_(\d+)\}", code)]
        output_count = meta.get("output_count", 0)
        if out_matches and max(out_matches) >= output_count:
            errors.append(f"[{op_name}] Code references {{out_{max(out_matches)}}} but output_count is {output_count}")

        comp_filename = op_name.lower() + ".comp"
        comp_file = COMP_DIR / comp_filename
        has_source = comp_file.exists()
        if not has_source and op_name.lower().endswith("_fp16"):
            base_comp = COMP_DIR / (op_name.lower()[:-5] + ".comp")
            if base_comp.exists() and "USE_FP16" in base_comp.read_text(encoding="utf-8"):
                has_source = True
        if not has_source:
            warnings.append(f"[{op_name}] Standalone shader {comp_filename} does not exist in {COMP_DIR}")

    print("\n--- Operation Classes Summary ---")
    for cls_name, count in sorted(op_classes.items()):
        print(f"  {cls_name:<16}: {count} operations")

    print("\n--- Audit Results ---")
    if warnings:
        print(f"[!] Warnings ({len(warnings)}):")
        for w in warnings:
            print(f"    - {w}")
    else:
        print("  [+] No warnings.")

    if errors:
        print(f"[x] Errors ({len(errors)}):")
        for e in errors:
            print(f"    - {e}")
        return False

    print("  [+] No errors. Dictionary metadata is structurally sound!")
    return True


def compile_shaders(force_all: bool = False):
    tool_kind, tool_path = find_compiler()
    if not tool_kind:
        print("[WARN] Neither glslc nor glslangValidator found. Skipping compilation.")
        return False

    comp_files = sorted(COMP_DIR.glob("*.comp"))
    SPV_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Compiling shaders from {COMP_DIR} ({len(comp_files)} total) with {tool_kind} ===")

    jobs = []
    for comp_file in comp_files:
        jobs.append((comp_file, SPV_DIR / f"{comp_file.stem}.spv", []))
        comp_text = comp_file.read_text(encoding="utf-8")
        if "USE_FP16" in comp_text and not (COMP_DIR / f"{comp_file.stem}_fp16.comp").exists():
            jobs.append((comp_file, SPV_DIR / f"{comp_file.stem}_fp16.spv", ["-DUSE_FP16"]))

    compiled = 0
    skipped = 0
    failed = 0

    for comp_file, spv_file, extra_flags in jobs:
        if not force_all and spv_file.exists() and spv_file.stat().st_mtime >= comp_file.stat().st_mtime:
            skipped += 1
            continue

        if tool_kind == "glslc":
            cmd = [tool_path, "--target-env=vulkan1.3", "-O", *extra_flags, str(comp_file), "-o", str(spv_file)]
        else:
            cmd = [tool_path, "-V", "--target-env", "vulkan1.3", *extra_flags, str(comp_file), "-o", str(spv_file)]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            compiled += 1
        else:
            failed += 1
            flag_note = " ".join(extra_flags)
            print(f"[FAIL] {comp_file.name} {flag_note}: {result.stderr.strip()}")

    print(f"\nCompilation complete: {compiled} compiled, {skipped} up-to-date, {failed} failed.")
    return failed == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    print("Shader Generator & Consistency Auditor")
    print(f"Source directory: {COMP_DIR}")
    print(f"Output directory: {SPV_DIR}\n")

    valid = audit_and_validate()
    if args.audit_only:
        return 0 if valid else 1

    compiled_ok = compile_shaders(force_all=args.all)
    return 0 if (valid and compiled_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
