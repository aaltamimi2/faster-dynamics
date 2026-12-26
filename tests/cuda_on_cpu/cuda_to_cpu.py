#!/usr/bin/env python3
"""Copy the gmx5x sources and rewrite launches and PTX assembly for tests/cuda_on_cpu. usage: cuda_to_cpu.py SRC_DIR OUT_DIR"""
import pathlib
import re
import sys

LAUNCH = re.compile(r"((?:[A-Za-z_]\w*::)*[A-Za-z_]\w*(?:<(?:[^;{}()]|\([^;{}()]*\))*?>)?)\s*<<<(.*?)>>>\s*\(", re.S)

# PTX statements of the engine: (distinctive text, C++ with the same result). asm("" : "+r"(v)) is also valid C++.
ASSEMBLY = [
    ("cp.async", '::cuda_on_cpu::die("cp.async");'), # only compiled for sm_80 and later
    ("rsqrt.approx.f32 %0, %1;", "y = 1.0f / std::sqrt(x);"),
    ("rsqrt.approx.ftz.f32 %0, %1;", "y = 1.0f / std::sqrt(x);"),
    ("rcp.approx.f32 %0, %1;", "y = 1.0f / x;"),
    ("selp.f32", "r = takeA ? a : b;"),
    ("shr.b32", "r = s > 31U ? 0U : v >> s;"),
    ("st.shared.u16", """const bool     keep = d < limit && (entry & bit) != 0U;
    v = __ballot_sync(0xffffffffU, keep);
    const unsigned k = 2U * __popc(v & below) + w;
    if (keep && k < lim2) { *reinterpret_cast<unsigned short*>(::cuda_on_cpu::machine().sharedBase + k + OFF) = val; }"""),
    ("setp.ne.u32", "v = __ballot_sync(0xffffffffU, a != b);"),
    ("setp.gt.u32", "if (unsigned(raw + bias) > span) { raw += add; }"),
    ("and.b32 %0, %1, %2;", "r = v & bit;"),
    ("and.b32 %0, %1, 65535;", "r = w & 65535U;"),
    ("shr.u32 %0, %1, 16;", "r = w >> 16;"),
    ("bfind.u32", "r = x ? 31 - __builtin_clz(x) : -1;"),
    ("setp.ne.s32 p, %3, 0;", "r = takeA ? a : b;"),
]
STATEMENT = re.compile(r'\basm\s*(?:volatile)?\s*\((?=\s*"[^"])(?:[^()"]|"(?:[^"\\]|\\.)*"|\([^()]*\))*\)\s*;')


RECIPROCAL = re.compile(r'"rcp\.approx\.ftz\.f32 %0, ?%1;"\s*:\s*"=f"\((\w+)\)\s*:\s*"f"\((\w+)\)')


def assembly(match):
    operands = RECIPROCAL.search(match.group(0))
    if operands:
        return f"{operands.group(1)} = __frcp_rn({operands.group(2)});"
    for text, code in ASSEMBLY:
        if text in match.group(0):
            return code
    raise SystemExit("unknown assembly: " + match.group(0))


def splitTop(text):
    """The parts between the commas that aren't in brackets"""
    parts, depth = [""], 0
    for c in text:
        depth += (c in "([{") - (c in ")]}")
        if c == "," and depth == 0:
            parts.append("")
        else:
            parts[-1] += c
    return parts


def sharedBytes(configuration):
    """Third part of <<<grid, block, shared, stream>>>, '0' if there is none"""
    parts = splitTop(configuration)
    return parts[2].strip() if len(parts) > 2 else "0"


def launch(match):
    kernel, configuration = match.groups()
    name = " ".join(kernel.split())
    # Which kernel it is matters only for the most shared memory it may ask for. A template whose arguments come from the call has no address, so all others don't say
    which = "static_cast<const char*>(nullptr)" if sharedBytes(configuration) == "0" else f"::cuda_on_cpu::addressOf({kernel})"
    return (f'::cuda_on_cpu::Launch({configuration}).call("{name}", {which}, '
            f"[=](auto... kernelArgument) {{ {kernel}(kernelArgument...); }})(")


def closing(text, at):
    """Behind the bracket that closes the one in front of `at`"""
    depth = 1
    while depth:
        depth += (text[at] in "([{") - (text[at] in ")]}")
        at += 1
    return at


BOUNDS = re.compile(r"__launch_bounds__\(")
NAME = re.compile(r"\s*[A-Za-z_]\w*\s*\(")
BODY = re.compile(r"(?:\s|//[^\n]*\n)*\{")


def bounds(text):
    """A card refuses a launch with more threads per block than __launch_bounds__ allows, so every kernel compares first"""
    out, at = [], 0
    for match in BOUNDS.finditer(text):
        end = closing(text, match.end())
        name = NAME.match(text, end)
        body = name and BODY.match(text, closing(text, name.end()))
        if body: # else a comment, or a declaration without a body
            most = splitTop(text[match.end():end - 1])[0]
            out.append(text[at:body.end()] + f" ::cuda_on_cpu::withinBounds({most});")
            at = body.end()
    return "".join(out) + text[at:]


def convert(text):
    text = STATEMENT.sub(assembly, text)
    text = bounds(text)
    text = text.replace("nb_detail::kernelFor(mode, l.async)<<<", "const auto shdForceKernel = nb_detail::kernelFor(mode, l.async);\n    shdForceKernel<<<")
    text, count = LAUNCH.subn(launch, text)
    if "<<<" in re.sub(r"//.*", "", text):
        raise SystemExit("unconverted CUDA launch")
    return text.replace("extern __shared__", "extern"), count


def main():
    source, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for path in sorted(source.iterdir()):
        if path.suffix in (".cu", ".cuh", ".hpp", ".inc", ".h"):
            text, count = convert(path.read_text())
            (out / path.name).write_text(text)
            total += count
    print(f"converted {total} launches into {out}")


if __name__ == "__main__":
    main()
