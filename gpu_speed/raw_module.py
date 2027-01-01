"""The kernel of `GBTDIonTheFly` (gb_run_wave_tdi_kernel) through cupy.RawModule, for measuring.

The source is the one of the packages, not a second version of it. CuPy's compiler (NVRTC) takes
device code only, so this file copies the sources into a folder and leaves out what is for the host:

* functions that carry none of the marks CUDA_DEVICE, CUDA_KERNEL, CUDA_CALLABLE_MEMBER (the "wraps"),
* the other kernels of the module,
* the headers of the C++ library, which NVRTC does not have (empty stand-ins).

What is left has to be compiled with `-default-device`: some declarations in the classes have no mark.
In the sources the same could be done with `#ifndef __CUDACC_RTC__`.

    python raw_module.py FOLDER GBT/cutils LAT/cutils GBGPU/cutils      write them into FOLDER, to look at them
"""
import re
import sys
from pathlib import Path

KERNEL = "gb_run_wave_tdi_kernel"
MARKS = re.compile(r"\bCUDA_(DEVICE|KERNEL|CALLABLE_MEMBER)\b|__device__|__global__")
# what the sources include from the C++ library and from LAPACK / cuSPARSE; the device code uses none of it
EMPTY = ["algorithm", "complex", "cstddef", "cstdint", "cstdio", "cstdlib", "iostream", "sstream", "stdexcept",
         "stdio.h", "string", "vector", "cmath"]
# of CUB the device code needs these two; the header for all of it has host functions
CUB = "#pragma once\n#include <cub/block/block_reduce.cuh>\n#include <cub/block/block_scan.cuh>\n"
MATH = """#pragma once
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifndef INFINITY
#define INFINITY ((float) (1e308 * 10.0))
#define NAN (INFINITY - INFINITY)
#endif
#ifndef NULL
#define NULL 0
#endif
namespace std {
using ::exp;
template <class T> struct complex { T re, im; __host__ __device__ T real() const { return re; }
                                    __host__ __device__ T imag() const { return im; } };
template <class C, class T> class basic_istream;
template <class C, class T> class basic_ostream;
template <class T> class vector;
class string;
}
"""


def without_comments(text):
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group().count("\n"), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def device_names(texts):
    """Names that a declaration marks as device code; the mark may be missing at the definition."""
    return {name for t in texts for name in
            re.findall(r"CUDA_(?:DEVICE|CALLABLE_MEMBER)\s+(?:virtual\s+|static\s+|inline\s+)*[\w:<>]+[\s*&]+(~?\w+)\s*\(", t)}


def device_part(text, names):
    """`text` without the function bodies that are for the host, and without the other kernels."""
    out, depth, done = [], 0, 0
    for m in re.finditer(r"[{}]", text):
        if m.group() == "{":
            if depth == 0:
                if re.search(r"\bnamespace\s+\w*\s*$", text[done:m.start()]):
                    continue                     # look inside a namespace
                start = m.start()
            depth += 1
            continue
        if depth == 0:
            continue                             # the end of a namespace
        depth -= 1
        if depth:
            continue
        head, block = text[done:start], text[start:m.end()]
        done = m.end()
        # the head of this block only: from the last ";" or preprocessor line on
        lines = re.split(r"(?:;|^[ \t]*#(?:[^\n]*\\\n)*[^\n]*$)", head, flags=re.M)
        own = lines[-1]
        before = head[:len(head) - len(own)]
        function = "(" in own and not re.search(r"\b(class|struct|enum|namespace|union)\b(?![^<]*>)", own)
        if function:
            name = re.findall(r"(~?\w+|operator\W+)\s*\(", own)[0]
            marks = re.sub(r"^[ \t]*#[^\n]*$", "", head, flags=re.M).split(";")[-1]   # may stand before an #ifdef
            kernel = re.search(r"CUDA_KERNEL|__global__", marks)
            if (kernel and name != KERNEL) or not (MARKS.search(marks) or name in names) or "std::basic_" in own:
                out.append(before + "\n" * (own + block).count("\n"))
                continue
        out.append(head + block)
    return "".join(out) + text[done:]


def write_sources(folder, cutils, direct=False):
    """Write the device code into `folder` and return the text for cupy.RawModule.

    cutils: the folders `cutils` of GPUBackendTools, lisatools and GBGPU, in this order.
    direct: call the amplitude and phase of the galactic binary by name. In the packages they are
    virtual methods, and no way of compiling turns these calls into ordinary ones.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    texts = {}
    read = lambda f: without_comments(f.read_text()).replace("#include <cub/cub.cuh>", '#include "cub_blocks.h"')
    for d in map(Path, cutils):
        for f in sorted(d.iterdir()):
            if f.suffix in (".h", ".hh", ".hpp") or f.name in ("Detector.cu", "lat_tdi_on_the_fly.cu"):
                texts.setdefault(f.name, read(f))
    main = read(Path(cutils[-1]) / "gb_tdi_on_the_fly.cu")
    main = main[:main.index("void gb_run_wave_tdi_wrap(")]       # nothing below is needed
    names = device_names([*texts.values(), main])
    if direct:
        key = "lat_tdi_on_the_fly.cu"
        texts[key], n = re.subn(r"= (get_(?:amp|phase)\()", r"= static_cast<GBTDIonTheFly *>(this)->GBTDIonTheFly::\1", texts[key])
        assert n == 3, "the calls of get_amp and get_phase have changed"
    for name, text in texts.items():
        (folder / name).write_text(device_part(text, names))
    for name in EMPTY:
        (folder / name).write_text("")
    (folder / "math.h").write_text(MATH)
    (folder / "cub_blocks.h").write_text(CUB)
    source = ('#include <math.h>\n#include "Detector.cu"\n#undef NUM_THREADS\n#include "gb_tdi_on_the_fly.hh"\n'
              '#include "lat_tdi_on_the_fly.cu"\n'
              + device_part(main, names))
    (folder / "kernel.cu").write_text(source)
    return source


if __name__ == "__main__":
    write_sources(sys.argv[1], sys.argv[2:5], direct="direct" in sys.argv)
