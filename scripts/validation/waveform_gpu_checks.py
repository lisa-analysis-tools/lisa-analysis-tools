"""Run waveform parity checks on the GPU box. Each test file gets its own process.

Run from the checkout being tested with its installed Python interpreter.
The ``direct`` suite covers the reference-free MBHB STFT of the same checkout.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


CASES = {
    "native": [
        ("tests/test_reftemplate_native.py::test_native_cuda_corrections",),
        ("tests/test_mbh_ragged_tdi.py::test_cuda_ragged_tdi",),
        ("tests/test_stft_track_sum.py::TrackSumGPUTest",),
        ("tests/test_emri_signed_moment.py::SignedMomentTest::test_cuda_quadrature_and_batch",),
        ("tests/test_mbh_merger_device.py::test_cuda_full_receiver[array]",),
        ("tests/test_reftemplate_fft.py::test_native_segment_delta_includes_exact_segments[cuda]",),
        ("tests/test_emri_device_paths_gpu.py::DevicePathsGPUTest",),
        ("tests/test_emri_mode_sum_kernel.py::ModeSumGPUTest",),
        ("tests/test_mbh_hermite_project.py::test_cuda_current_stream",),
        ("tests/test_mbh_hermite_phase_guard.py", "-k", "cuda"),
        ("tests/test_mbh_hermite_signal.py", "-k", "cupy"),
        ("tests/test_native_knot_grid.py", "-k", "cupy"),
        ("tests/test_mbh_native_device_dispatch.py", "-k", "cupy"),
        # last: the heaviest selection (two FEW generators), so its failure stops no other one
        ("tests/test_emri_dense_fallback.py::DenseFallbackCUDATest",),
    ],
    "jax": [
        ("tests/test_mbh_response_epoch.py::test_response_epoch_cuda",),
        ("tests/test_mbh_merger_device.py::test_cuda_full_receiver[jax]",),
        ("tests/test_mbh_merger_device.py::test_cuda_public_phentax",),
        ("tests/test_jax_reftemplate.py::test_cuda_corrections",),
        ("tests/test_jax_direct_emri.py::test_cuda_fresnel_projector",),
    ],
    "direct": [
        ("tests/test_mbh_merger_device.py", "-k", "cuda"),
        ("tests/test_mbh_direct_merger.py::test_cuda_shared_samples_before_overlapping_ffts",),
        ("tests/test_direct_stft_batch.py", "-k", "cuda"),
        ("tests/test_direct_stft_gpu.py",),
        ("tests/test_direct_stft_native.py::test_cuda_family_track",),
        ("tests/test_direct_stft_jax.py::test_cuda_family_samples",),
    ],
}


def verify_report(path):
    cases = ET.parse(path).findall(".//testcase")
    if not cases:
        raise ValueError("pytest reported no test cases")
    for case in cases:
        for outcome in ("skipped", "failure", "error"):
            result = case.find(outcome)
            if result is not None:
                raise ValueError(f"{case.get('name')}: {outcome}: {result.get('message')}")
    return len(cases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=CASES, required=True)
    args = p.parse_args()
    root = Path.cwd()
    import lisatools

    import cupy

    if cupy.cuda.runtime.getDeviceCount() < 1:
        p.error("No visible CUDA device")
    print(f"Tests from {root}, package {lisatools.__file__}, "
          f"device {cupy.cuda.Device().id}", flush=True)
    test_count = 0
    with tempfile.TemporaryDirectory() as tmp:
        for index, selection in enumerate(CASES[args.suite]):
            report = Path(tmp) / f"{index}.xml"
            command = [sys.executable, "-m", "pytest", "-q", *selection, f"--junitxml={report}"]
            subprocess.run(command, cwd=root, check=True)
            test_count += verify_report(report)
    print(f"{args.suite}: {test_count} GPU cases passed")


if __name__ == "__main__":
    main()
