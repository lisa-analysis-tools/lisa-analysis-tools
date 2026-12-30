"""Check an installed CUDA plug-in wheel of lisaanalysistools on a machine without a GPU.

    python tools/smoke_cuda.py cuda12x

Needs the CPU wheels and the plug-ins of lisaanalysistools and gpubackendtools, and NVIDIA's
libraries (from the system or from pip). It loads both plug-ins, which fails if a symbol is
supplied by nothing, fills the table of the backend, and checks that a CUDA error becomes a
Python exception. It does not run anything on a GPU.
"""

import ctypes
import dataclasses
import sys

from gpubackendtools.gpubackendtools import Cuda12xBackend, Cuda13xBackend

import lisatools
from lisatools.cutils import LISAToolsCuda12xBackend, LISAToolsCuda13xBackend

# For each flavor: load NVIDIA's libraries, load the plug-ins
LOADERS = {
    "cuda12x": (
        Cuda12xBackend.cuda12x_dynlib_loader,
        LISAToolsCuda12xBackend.cuda12x_module_loader,
    ),
    "cuda13x": (
        Cuda13xBackend.cuda13x_dynlib_loader,
        LISAToolsCuda13xBackend.cuda13x_module_loader,
    ),
}


class DLTensor(ctypes.Structure):
    """``DLManagedTensor`` of the DLPack standard, flattened."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("ndim", ctypes.c_int32),
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.c_void_p),
        ("byte_offset", ctypes.c_uint64),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


KEEP = []  # the memory behind the capsules below


def pretended_gpu_array(size, kind="float"):
    """DLPack capsule of a float64 or int32 array on GPU 0 that does not exist."""
    shape = (ctypes.c_int64 * 1)(size)
    code, bits = {"float": (2, 64), "int": (0, 32)}[kind]
    tensor = DLTensor(
        data=0x1000, device_type=2, ndim=1, code=code, bits=bits, lanes=1, shape=shape
    )
    KEEP.extend([shape, tensor])
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype = ctypes.py_object
    new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return new_capsule(ctypes.addressof(tensor), b"dltensor", None)


def main(flavor):
    print(f"lisatools {lisatools.__version__} in {lisatools.__file__}")
    load_nvidia_libraries, load_plugins = LOADERS[flavor]
    load_nvidia_libraries()
    methods = load_plugins()
    print(f"loaded {sys.modules[f'lisatools_backend_{flavor}.pycppdetector'].__file__}")
    names = [field.name for field in dataclasses.fields(methods)]
    missing = [name for name in names if getattr(methods, name) is None]
    assert not missing, f"the plug-in lacks {missing}"
    print(f"{len(names)} entries of the backend are filled")

    if lisatools.has_backend(flavor):
        print("this machine has a GPU: run the GPU tests here, too")
        return

    # Without a GPU the first CUDA call fails. The process must survive that.
    n = 4
    arrays = [pretended_gpu_array(n * size) for size in (18, 6, 9)]
    arrays += [pretended_gpu_array(6, "int") for _ in range(3)]
    orbits = methods.OrbitsWrap(0.0, 1.0, n, 0.0, 1.0, n, *arrays, 2.5e9)
    try:
        orbits.get_pos_wrap(
            *[pretended_gpu_array(n) for _ in range(4)], pretended_gpu_array(n, "int"), n
        )
    except RuntimeError as error:
        print(f"get_pos_wrap: RuntimeError: {error}")
    else:
        raise AssertionError("get_pos_wrap must fail without a GPU")
    print(f"{flavor} wheel ok (loaded; not run on a GPU)")


if __name__ == "__main__":
    main(sys.argv[1])
