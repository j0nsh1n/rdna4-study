#!/usr/bin/env python3
# N17: write the FP8 saturation shaders, the input file and compile them. Usage: gen_fp8sat.py [outdir=src/study/fp8sat]
import os, struct, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp8sat_lib as L
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "study", "fp8sat")
os.makedirs(out, exist_ok=True)
xs = L.inputs()
failed = 0
open(os.path.join(out, "input.bin"), "wb").write(struct.pack("<%df" % len(xs), *xs))
for name in L.SHADERS:
    p = os.path.join(out, name + ".comp")
    open(p, "w").write(L.shader_source(name))
    r = subprocess.run(["glslc", "--target-env=vulkan1.3", "-O0", p, "-o", os.path.join(out, name + ".spv")], capture_output=True, text=True)
    print(name, "ok" if r.returncode == 0 else "FAILED\n" + r.stderr)
    failed += r.returncode != 0
    r = subprocess.run(["glslc", "--target-env=vulkan1.3", "-O", p, "-o", os.path.join(out, name + "_O.spv")], capture_output=True, text=True)
    print(name + "_O", "ok" if r.returncode == 0 else "FAILED\n" + r.stderr)
    failed += r.returncode != 0
print(len(xs), "inputs")
if failed:
    sys.exit("%d shader compile(s) FAILED" % failed)
