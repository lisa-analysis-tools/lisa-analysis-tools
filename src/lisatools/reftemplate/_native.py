"""Choose a compiled correction at factory construction; the array oracle stays selectable."""


def resolve_kernel(waveform, correction_backend, name):
    if correction_backend == "array":
        return None
    if correction_backend not in ("auto", "native"):
        raise ValueError(f"Unknown native correction backend {correction_backend!r}")
    kernel = getattr(getattr(waveform, "backend", None), name, None)
    if callable(kernel):
        return kernel
    if correction_backend == "native":
        raise RuntimeError(f"The waveform backend does not provide {name}; rebuild its native extension")
    return None
