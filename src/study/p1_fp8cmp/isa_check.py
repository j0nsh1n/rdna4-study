#!/usr/bin/env python3
"""Compare the mul_mat_fp8_wmma<true> device instruction stream in two files.

Each input (harness binary/object or llama.cpp object) is copied beside the
harness build folder, its offload bundle is extracted with llvm-objdump
--offloading, and the amdgcn code is disassembled. Lines are normalised by
dropping addresses and <symbol+offset> annotations, keeping instruction
bytes and text. Prints ISA-IDENTICAL or ISA-DIFFER and exits non-zero on
any difference, missing symbol, or unparsable disassembly line.
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

SYMBOL = "_ZL16mul_mat_fp8_wmmaILb1EEvPKhPKfPfS3_iii"
INSTR = re.compile(r"^\s+(.*?)\s*//\s*[0-9a-fA-F]+:\s*(.*)$")


def die(msg):
    print(f"isa_check: ISA-DIFFER {msg}", file=sys.stderr)
    sys.exit(1)


def device_elf(objdump, path, tmpdir, label):
    dest = os.path.join(tmpdir, label)
    shutil.copyfile(path, dest)
    hdr = subprocess.run([objdump, "-h", dest], capture_output=True, text=True)
    if "elf64-amdgpu" in hdr.stdout:
        return dest
    r = subprocess.run([objdump, "--offloading", dest], capture_output=True, text=True)
    if r.returncode != 0:
        die(f"llvm-objdump --offloading failed for {path}: {r.stderr.strip()}")
    bundles = sorted(glob.glob(dest + "*.hip-amdgcn-*"))
    if len(bundles) != 1:
        die(f"expected one amdgcn bundle from {path}, found {bundles}")
    return bundles[0]


def stream(objdump, elf):
    r = subprocess.run(
        [objdump, "-d", f"--disassemble-symbols={SYMBOL}", elf],
        capture_output=True, text=True)
    if r.returncode != 0:
        die(f"llvm-objdump -d failed for {elf}: {r.stderr.strip()}")
    lines = []
    for ln in r.stdout.splitlines():
        if ln.strip() == "...":
            break  # objdump elides trailing padding after s_endpgm
        m = INSTR.match(ln)
        if m:
            text = re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", m.group(1))).strip()
            byt = re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", m.group(2))).strip()
            lines.append(f"{byt} {text}")
        elif ln.startswith("\t") and not ln.startswith("\t.amdgcn_target"):
            die(f"unparsable instruction line in {elf}: {ln.strip()!r}")
    # Trailing v_illegal words are section alignment padding before the next
    # kernel, not part of this kernel's instruction stream.
    while lines and lines[-1] == "00000000 v_illegal":
        lines.pop()
    if not lines:
        die(f"symbol {SYMBOL} not found in {elf}")
    return lines


def main(argv):
    objdump = "llvm-objdump"
    args = []
    i = 1
    while i < len(argv):
        if argv[i] == "--objdump" and i + 1 < len(argv):
            objdump = argv[i + 1]
            i += 2
        else:
            args.append(argv[i])
            i += 1
    if len(args) != 2:
        print("usage: isa_check.py HARNESS LLAMA_OBJ [--objdump PATH]", file=sys.stderr)
        return 2
    harness, llama = args
    if not shutil.which(objdump) and not os.path.exists(objdump):
        die(f"llvm-objdump not found: {objdump}")
    anchor = os.path.dirname(os.path.abspath(harness))
    with tempfile.TemporaryDirectory(prefix=".isa-", dir=anchor) as tmp:
        a = stream(objdump, device_elf(objdump, harness, tmp, "harness"))
        b = stream(objdump, device_elf(objdump, llama, tmp, "llama"))
    if a == b:
        print(f"ISA-IDENTICAL mul_mat_fp8_wmma<true> instructions={len(a)} "
              f"harness={harness} llama={llama}")
        return 0
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            print(f"isa_check: ISA-DIFFER first difference at instruction {i}:\n"
                  f"  harness: {x}\n  llama:   {y}", file=sys.stderr)
            break
    else:
        print(f"isa_check: ISA-DIFFER length harness={len(a)} llama={len(b)}",
              file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main(sys.argv)
