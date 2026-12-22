# N17: shader table, input set and expected values for the FP8 (e4m3) saturation test. Shared by gen_fp8sat.py and fp8sat_check.py.
import math, random, struct

HEAD = """#version 450
#extension GL_EXT_float_e4m3 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer In { float x[]; };
layout(std430, binding = 1) buffer Out { uint o[]; };
layout(push_constant) uniform PC { float one; uint flag; uint n; uint count; } pc;
uint bits(floate4m3_t v) { return uint(floate4m3BitsToUintEXT(v)); }
floate4m3_t cp(float v) { return floate4m3_t(v); }
floate4m3_t cs(float v) { floate4m3_t r; saturatedConvertEXT(r, v); return r; }
"""
# the return-value form of cs() crashed glslang (not glslc); noted in RESULTS.md. cs() above is replaced by an out-parameter version below.
HEAD = HEAD.replace("floate4m3_t cs(float v) { floate4m3_t r; saturatedConvertEXT(r, v); return r; }",
                    "void cs(out floate4m3_t r, float v) { saturatedConvertEXT(r, v); }")

MAIN = "void main() {\n  uint i = gl_GlobalInvocationID.x;\n  if (i >= pc.count) return;\n  float v = x[i];\n"

# name -> (description, body, kinds): kinds(i) = (kind of o[2i], kind of o[2i+1]); kinds: P plain, S saturating, FS = S result widened, x2, converted plain,
# FP = plain result widened, x2, converted saturating, U = flag-unset marker (not used with flag=1)
SHADERS = {
 "plain": ("plain only (o0, o1 both plain)", "  floate4m3_t a = cp(v), b = cp(v * pc.one);\n  o[2*i] = bits(a); o[2*i+1] = bits(b);\n", lambda i: ("P", "P")),
 "sat": ("saturating only (o0, o1 both saturating)", "  floate4m3_t a, b; cs(a, v); cs(b, v * pc.one);\n  o[2*i] = bits(a); o[2*i+1] = bits(b);\n", lambda i: ("S", "S")),
 "straight_ps": ("straight line: plain then saturating, same input", "  floate4m3_t a = cp(v);\n  floate4m3_t b; cs(b, v);\n  o[2*i] = bits(a); o[2*i+1] = bits(b);\n", lambda i: ("P", "S")),
 "straight_sp": ("straight line: saturating then plain, same input", "  floate4m3_t b; cs(b, v);\n  floate4m3_t a = cp(v);\n  o[2*i] = bits(a); o[2*i+1] = bits(b);\n", lambda i: ("P", "S")),
 "alt4": ("P S P S in one block (o0 = last P, o1 = last S)", "  floate4m3_t a = cp(v); floate4m3_t b; cs(b, v);\n  floate4m3_t a2 = cp(v * pc.one); floate4m3_t b2; cs(b2, v * pc.one);\n  o[2*i] = bits(a2); o[2*i+1] = bits(b2);\n", lambda i: ("P", "S")),
 "loop_both": ("loop body holds both kinds (last iteration stored)", "  floate4m3_t a, b;\n  for (uint k = 0; k < pc.n; k++) {\n    float w = v * pc.one;\n    a = cp(w); cs(b, w);\n  }\n  o[2*i] = bits(a); o[2*i+1] = bits(b);\n", lambda i: ("P", "S")),
 "loop_alt": ("loop where even iterations convert plain and odd iterations saturating", "  floate4m3_t a = cp(0.0), b; cs(b, 0.0);\n  for (uint k = 0; k < pc.n; k++) {\n    float w = v * pc.one;\n    if ((k & 1u) == 0u) a = cp(w); else cs(b, w);\n  }\n  o[2*i] = bits(a); o[2*i+1] = bits(b);\n", lambda i: ("P", "S")),
 "branch_sat_in": ("plain outside, saturating under a uniform branch (flag=1)", "  floate4m3_t a = cp(v);\n  uint r = 0xAAu;\n  if (pc.flag != 0u) { floate4m3_t b; cs(b, v); r = bits(b); }\n  o[2*i] = bits(a); o[2*i+1] = r;\n", lambda i: ("P", "S")),
 "branch_plain_in": ("saturating outside, plain under a uniform branch (flag=1)", "  floate4m3_t b; cs(b, v);\n  uint r = 0xAAu;\n  if (pc.flag != 0u) { floate4m3_t a = cp(v); r = bits(a); }\n  o[2*i] = r; o[2*i+1] = bits(b);\n", lambda i: ("P", "S")),
 "branch_div": ("divergent branch on lane parity: even lanes P then S, odd lanes S then P", "  uint ra, rb;\n  if ((i & 1u) == 0u) { floate4m3_t a = cp(v); floate4m3_t b; cs(b, v); ra = bits(a); rb = bits(b); }\n  else { floate4m3_t b; cs(b, v); floate4m3_t a = cp(v); ra = bits(b); rb = bits(a); }\n  o[2*i] = ra; o[2*i+1] = rb;\n", lambda i: ("P", "S") if i % 2 == 0 else ("S", "P")),
 "helpers": ("two helper functions (one plain, one saturating) called in one block", "  floate4m3_t a = cp(v);\n  floate4m3_t b; cs(b, v);\n  o[2*i] = bits(a); o[2*i+1] = bits(b);\n", lambda i: ("P", "S")),  # replaced by the helper form below
 "feed_sat_to_plain": ("saturating result converted back to float, scaled by 2, then converted plain", "  floate4m3_t a; cs(a, v);\n  float back = float(a) * 2.0 * pc.one;\n  floate4m3_t b = cp(back);\n  o[2*i] = bits(a); o[2*i+1] = bits(b);\n", lambda i: ("S", "FS")),
 "feed_plain_to_sat": ("plain result converted back to float, scaled by 2, then converted saturating", "  floate4m3_t a = cp(v);\n  float back = float(a) * 2.0 * pc.one;\n  floate4m3_t b; cs(b, back);\n  o[2*i] = bits(a); o[2*i+1] = bits(b);\n", lambda i: ("P", "FP")),
}
HELPERS_SHADER = """
floate4m3_t h_plain(float w) { return cp(w); }
void h_sat(out floate4m3_t r, float w) { cs(r, w); }
floate4m3_t h_mixed(float w, out floate4m3_t s) { cs(s, w); return cp(w); }
"""
SHADERS["helpers"] = ("two helper functions (plain, saturating) plus one helper that holds both", HELPERS_SHADER,
  "  floate4m3_t a = h_plain(v);\n  floate4m3_t b; h_sat(b, v);\n  floate4m3_t s2; floate4m3_t a2 = h_mixed(v * pc.one, s2);\n  o[2*i] = bits(a2); o[2*i+1] = bits(s2);\n", lambda i: ("P", "S"))

def shader_source(name):
    t = SHADERS[name]
    if len(t) == 3:
        _, body, kinds = t
        return HEAD + MAIN + body + "}\n"
    _, pre, body, kinds = t
    return HEAD + pre + MAIN + body + "}\n"

def kinds_of(name):
    t = SHADERS[name]
    return t[-1]

def decode(c):
    s = -1.0 if c & 0x80 else 1.0
    e, m = (c >> 3) & 15, c & 7
    if e == 15 and m == 7: return float("nan")
    if e == 0: return s * m * 2.0 ** -9
    return s * (1 + m / 8.0) * 2.0 ** (e - 7)

def encode(x, sat):
    """Model: round to nearest even, max finite 448, overflow (> 464 after rounding) NaN (plain) or 448 (saturating). inf: NaN / 448. NaN in: NaN."""
    if x != x: return 0x7F
    neg = math.copysign(1.0, x) < 0
    v = abs(x)
    sg = 0x80 if neg else 0
    if math.isinf(v):
        return sg | (0x7E if sat else 0x7F)
    if v < 2.0 ** -6:
        m = round_even(v / 2.0 ** -9)
        return sg | m  # m == 8 is the smallest normal, code 0x08
    e = math.floor(math.log2(v))
    if 2.0 ** e > v: e -= 1
    if 2.0 ** (e + 1) <= v: e += 1
    m = round_even((v / 2.0 ** e - 1) * 8)
    if m == 8: e += 1; m = 0
    code = ((e + 7) << 3) | m
    if code > 0x7E:
        return sg | (0x7E if sat else 0x7F)
    return sg | code

def round_even(t):
    f = math.floor(t); d = t - f
    if d > 0.5: return f + 1
    if d < 0.5: return f
    return f if f % 2 == 0 else f + 1

def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]

def expected(kind, x):
    """returns (code, open_alt) ; open_alt is a second acceptable code where the spec text leaves the case open, else None"""
    if kind == "P": c = encode(x, False)
    elif kind == "S": c = encode(x, True)
    else: raise ValueError(kind)
    alt = None
    ax = abs(x)
    if kind == "P" and 448.0 < ax <= 464.0:
        alt = 0x7F  # reading "out-of-range = above the largest finite value" would give NaN for the whole (448, 464] band
    return c, alt

def expected_feed(kind, x):
    if kind == "FS":  # o1 = plain(2 * float(sat(x)))
        s = decode(encode(x, True)); return encode(f32(s * 2.0), False), None
    if kind == "FP":  # o1 = sat(2 * float(plain(x)))
        p = decode(encode(x, False)); return encode(f32(p * 2.0), True), None
    raise ValueError(kind)

def exp_for(kind, x):
    return expected_feed(kind, x) if kind in ("FS", "FP") else expected(kind, x)

def is_nan_code(c): return (c & 0x7F) == 0x7F

def inputs():
    named = [0.0, -0.0, 1.0, -1.0]
    for v in (447, 448, 449, 463, 464, 465, 480, 500, 1000, 65504, 1e30):
        named += [float(v), -float(v)]
    named += [float("inf"), float("-inf"), float("nan")]
    rnd = random.Random(20261206)
    named += [f32(rnd.uniform(-2000.0, 2000.0)) for _ in range(10000)]
    return [f32(v) for v in named]

def input_class(x):
    if x != x: return "NaN"
    if math.isinf(x): return "inf"
    a = abs(x)
    if a <= 448.0: return "in range (<=448)"
    if a <= 464.0: return "(448,464]"
    return ">464 finite"
