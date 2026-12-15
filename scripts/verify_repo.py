#!/usr/bin/env python3

import argparse
import io
import os
import pathlib
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
from collections import deque

ROOT = pathlib.Path(__file__).resolve().parent.parent

PRUNE_DIRS = {
    "build", "mujoco", "vulkanml_sdk", ".git", "__pycache__",
    "data", "archive", "output", "temp", "logs", ".vs", ".vscode",
    ".VSCodeCounter", ".sourcedive", "backup", "node_modules"
}
EXCLUDED_THIRD_PARTY = {
    pathlib.Path("include/helper/json.hpp"),
    pathlib.Path("include/helper/magic_enum.hpp"),
    pathlib.Path("include/helper/stb_image.h"),
    pathlib.Path("include/helper/stb_image_write.h"),
}
BACKEND_FORBIDDEN_DIRS = ("engine/", "ops/")
BACKEND_FORBIDDEN_EXACT = {
    "math/tensor_impl.h",
    "math/cpu_tensor_impl.h",
    "math/gpu_tensor_impl.h",
}
ALLOWED_PUBLIC_ENGINE_HEADERS = {
    "engine/data_type.h",
    "engine/loss_scaler.h",
    "engine/async_data_pipeline.h",
}
RAW_STR_PREFIX_RE = re.compile(r'^(?:u8|u|U|L)?R"([^()\\\s\x00-\x1f]{0,16})\(')
INCLUDE_RE = re.compile(r'#\s*include\s*["<]([^">]+)[">]')


def is_ident_or_num_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def is_numeric_digit_separator(src: str, quote_idx: int) -> bool:
    if quote_idx <= 0:
        return False
    prev = src[quote_idx - 1]
    if prev not in "0123456789abcdefABCDEF":
        return False
    j = quote_idx - 1
    while j >= 0 and (src[j] in "0123456789abcdefABCDEFxXbBuUlL_'."):
        j -= 1
    token_start = j + 1
    return token_start < quote_idx and src[token_start].isdigit()


def match_cmake_bracket(src: str, pos: int) -> int:
    if pos >= len(src) or src[pos] != "[":
        return -1
    j = pos + 1
    while j < len(src) and src[j] == "=":
        j += 1
    if j < len(src) and src[j] == "[":
        eq_count = j - (pos + 1)
        close = "]" + ("=" * eq_count) + "]"
        end_pos = src.find(close, j + 1)
        return len(src) if end_pos == -1 else end_pos + len(close)
    return -1


def has_comments_cpp_glsl(src: str, is_glsl: bool = False):
    n = len(src)
    i = 0
    line = 1
    found = []
    while i < n:
        ch = src[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if not is_glsl and ch in ("R", "u", "U", "L") and (i == 0 or not is_ident_or_num_char(src[i - 1])):
            m = RAW_STR_PREFIX_RE.match(src[i:i + 32])
            if m:
                delim = m.group(1)
                end_marker = ")" + delim + '"'
                end_pos = src.find(end_marker, i + m.end())
                if end_pos != -1:
                    lit_end = end_pos + len(end_marker)
                    line += src[i:lit_end].count("\n")
                    i = lit_end
                    continue
        if ch == '"':
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    if src[i + 1] == "\n":
                        line += 1
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    break
                if src[i] == "\n":
                    line += 1
                i += 1
            continue
        if ch == "'":
            if not is_glsl and is_numeric_digit_separator(src, i):
                i += 1
                continue
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == "'" or src[i] == "\n":
                    if src[i] == "\n":
                        line += 1
                    i += 1
                    break
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            found.append((line, "//"))
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            found.append((line, "/*"))
            end_pos = src.find("*/", i + 2)
            if end_pos == -1:
                break
            line += src[i:end_pos + 2].count("\n")
            i = end_pos + 2
            continue
        i += 1
    return found


def has_comments_cmake(src: str):
    n = len(src)
    i = 0
    line = 1
    found = []
    while i < n:
        ch = src[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch == '"':
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    break
                if src[i] == "\n":
                    line += 1
                i += 1
            continue
        if ch == "[":
            bend = match_cmake_bracket(src, i)
            if bend != -1:
                line += src[i:bend].count("\n")
                i = bend
                continue
        if ch == "#":
            found.append(line)
            while i < n and src[i] != "\n":
                i += 1
            continue
        i += 1
    return found


def has_comments_python(src: str):
    found = []
    reader = io.StringIO(src).readline
    for tok in tokenize.generate_tokens(reader):
        if tok.type == tokenize.COMMENT:
            srow, scol = tok.start
            if srow == 1 and scol == 0 and tok.string.startswith("#!"):
                continue
            found.append(srow)
    return found


def check_zero_vulkan_bfs():
    inc_root = ROOT / "include"
    start = inc_root / "helper" / "vulkan_ml.h"
    if not start.is_file():
        print("[FAIL] Zero-Vulkan BFS: include/helper/vulkan_ml.h missing")
        return False

    visited = set()
    queue = deque(["helper/vulkan_ml.h"])
    vulkan_leaks = []
    backend_leaks = []

    while queue:
        rel = queue.popleft()
        if rel in visited:
            continue
        visited.add(rel)

        if rel in BACKEND_FORBIDDEN_EXACT or (
            rel.startswith(BACKEND_FORBIDDEN_DIRS) and rel not in ALLOWED_PUBLIC_ENGINE_HEADERS
        ):
            backend_leaks.append(rel)

        p = inc_root / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for inc in INCLUDE_RE.findall(txt):
            if "vulkan/vulkan" in inc or inc == "vulkan.h":
                vulkan_leaks.append(f"{rel} -> {inc}")
            cand = inc_root / inc
            if cand.is_file():
                queue.append(pathlib.Path(inc).as_posix())
            else:
                sib = p.parent / inc
                if sib.is_file() and inc_root in sib.resolve().parents:
                    queue.append(sib.resolve().relative_to(inc_root.resolve()).as_posix())

    ok = not vulkan_leaks and not backend_leaks
    print(f"[{'PASS' if ok else 'FAIL'}] Zero-Vulkan Public BFS: headers={len(visited)}, vulkan_leaks={len(vulkan_leaks)}, backend_leaks={len(backend_leaks)}")
    for x in vulkan_leaks + backend_leaks:
        print(f"    LEAK: {x}")
    return ok


def check_cmake_sdk_isolation():
    cfg_in = (ROOT / "cmake" / "VulkanMLConfig.cmake.in").read_text(encoding="utf-8")
    cm = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    ok = True
    if "find_dependency(Vulkan" in cfg_in or "VULKANML_VULKAN_INCLUDE_DIR" in cfg_in:
        print("[FAIL] cmake/VulkanMLConfig.cmake.in still leaks Vulkan SDK configuration")
        ok = False
    if 'PATTERN "ops" EXCLUDE' not in cm or 'PATTERN "engine" EXCLUDE' not in cm:
        print("[FAIL] CMakeLists.txt SDK install() does not exclude backend directories")
        ok = False
    if "target_link_libraries(vulkanml_core PRIVATE Vulkan::Vulkan)" not in cm:
        print("[FAIL] CMakeLists.txt does not link Vulkan::Vulkan as PRIVATE on vulkanml_core")
        ok = False
    if ok:
        print("[PASS] CMake & SDK Isolation Gate")
    return ok


def check_zero_comments():
    cpp_glsl = []
    for sub in ("include", "src", "apps", "tests", "compute_shader/comp"):
        base = ROOT / sub
        if not base.exists():
            continue
        for dp, dn, fn in os.walk(base):
            dn[:] = [d for d in dn if d not in PRUNE_DIRS]
            for f in sorted(fn):
                p = pathlib.Path(dp) / f
                rel = p.relative_to(ROOT)
                if rel in EXCLUDED_THIRD_PARTY:
                    continue
                if sub == "compute_shader/comp" and p.suffix == ".comp":
                    cpp_glsl.append(p)
                elif sub != "compute_shader/comp" and p.suffix in (".h", ".hpp", ".cpp"):
                    cpp_glsl.append(p)

    for p in sorted(ROOT.glob("*.cpp")):
        cpp_glsl.append(p)

    cmake_files = [
        ROOT / rel for rel in ("CMakeLists.txt", "cmake/VulkanMLConfig.cmake.in", "cmake/CompileShaders.cmake")
        if (ROOT / rel).exists()
    ]

    py_files = []
    for dp, dn, fn in os.walk(ROOT):
        dn[:] = [d for d in dn if d not in PRUNE_DIRS]
        for f in sorted(fn):
            if f.endswith(".py"):
                py_files.append(pathlib.Path(dp) / f)

    bad = []
    for p in sorted(set(cpp_glsl)):
        txt = p.read_text(encoding="utf-8", errors="strict")
        hits = has_comments_cpp_glsl(txt, is_glsl=(p.suffix == ".comp"))
        if hits:
            bad.append((p.relative_to(ROOT), hits[:3]))
    for p in cmake_files:
        txt = p.read_text(encoding="utf-8", errors="strict")
        hits = has_comments_cmake(txt)
        if hits:
            bad.append((p.relative_to(ROOT), hits[:3]))
    for p in sorted(set(py_files)):
        txt = p.read_text(encoding="utf-8", errors="strict")
        hits = has_comments_python(txt)
        if hits:
            bad.append((p.relative_to(ROOT), hits[:3]))
        py_compile.compile(str(p), doraise=True)

    ok = len(bad) == 0
    print(f"[{'PASS' if ok else 'FAIL'}] Zero-Comment Gate: cpp_glsl={len(set(cpp_glsl))}, cmake={len(cmake_files)}, py={len(set(py_files))}, hits={len(bad)}")
    for rel, h in bad[:20]:
        print(f"    COMMENT: {rel} -> {h}")
    return ok


def check_shaders(compile_all: bool):
    comp_dir = ROOT / "compute_shader" / "comp"
    spv_dir = ROOT / "compute_shader" / "spv"
    comps = sorted(comp_dir.glob("*.comp"))
    spvs = sorted(spv_dir.glob("*.spv"))

    expected_targets = []
    for comp in comps:
        expected_targets.append((comp, comp.stem, []))
        comp_text = comp.read_text(encoding="utf-8")
        if "USE_FP16" in comp_text and not (comp_dir / f"{comp.stem}_fp16.comp").exists():
            expected_targets.append((comp, f"{comp.stem}_fp16", ["-DUSE_FP16"]))

    expected_stems = {stem for _, stem, _ in expected_targets}
    spv_stems = {p.stem for p in spvs}
    missing_spv = sorted(expected_stems - spv_stems)
    extra_spv = sorted(spv_stems - expected_stems)
    ok = bool(comps) and not missing_spv and not extra_spv
    print(f"[{'PASS' if ok else 'FAIL'}] Shader Parity Gate: comp={len(comps)}, expected_spv={len(expected_stems)}, spv={len(spvs)}, missing={len(missing_spv)}, extra={len(extra_spv)}")
    if not compile_all:
        return ok

    glslc = shutil.which("glslc")
    if not glslc:
        sdk = os.environ.get("VULKAN_SDK", "")
        if sdk and (pathlib.Path(sdk) / "Bin" / "glslc.exe").is_file():
            glslc = str(pathlib.Path(sdk) / "Bin" / "glslc.exe")
        elif pathlib.Path("C:/VulkanSDK/1.4.341.1/Bin/glslc.exe").is_file():
            glslc = "C:/VulkanSDK/1.4.341.1/Bin/glslc.exe"
    if not glslc:
        print("[FAIL] glslc not found for --compile-shaders check")
        return False

    failures = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        for comp, out_stem, extra_flags in expected_targets:
            out_spv = tmp / f"{out_stem}.spv"
            r = subprocess.run([glslc, "--target-env=vulkan1.3", "-O", *extra_flags, str(comp), "-o", str(out_spv)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                failures.append((out_stem, r.stderr.strip()))

    compile_ok = len(failures) == 0
    print(f"[{'PASS' if compile_ok else 'FAIL'}] GLSL Dry-Compile Gate: {len(expected_targets) - len(failures)}/{len(expected_targets)} compiled cleanly")
    for name, err in failures[:10]:
        print(f"    GLSL ERROR {name}: {err}")
    return ok and compile_ok


def check_ctest():
    r = subprocess.run(["ctest", "--test-dir", str(ROOT / "build"), "--output-on-failure"], check=False)
    ok = (r.returncode == 0)
    print(f"[{'PASS' if ok else 'FAIL'}] CTest Gate (exit={r.returncode})")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-shaders", action="store_true")
    parser.add_argument("--run-ctest", action="store_true")
    args = parser.parse_args()

    results = [
        check_zero_vulkan_bfs(),
        check_cmake_sdk_isolation(),
        check_zero_comments(),
        check_shaders(compile_all=args.compile_shaders),
    ]
    if args.run_ctest:
        results.append(check_ctest())

    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
