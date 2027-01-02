"""Break one thing at a time and see that a test fails. Run from the folder that holds the packages."""
import subprocess, sys
L, G, B = "LISAanalysistools/", "GBGPU/", "BBHx/"
P = L + "src/lisatools/jax/"
CHUNK, TDI = "tests/test_jax_chunked_het.py", "tests/test_tdi_fly_against_jax.py"
CASES = [
 ("projection: term with the wrong sign", P + "response/projection.py", "strain[0] - strain[1]", "strain[1] - strain[0]", L, TDI, "against_cpp or written_out"),
 ("projection: weight of the cross polarization", P + "response/projection.py", "jax.lax.complex(plus * sin2psi, -cross * cos2psi)", "jax.lax.complex(plus * sin2psi, cross * cos2psi)", L, TDI, "written_out"),
 ("projection: no zero outside of the orbits", P + "response/projection.py", "return jnp.where(orbits.has(t)[..., None], channels, 0.0)", "return channels", L, TDI, "ends"),
 ("projection: no guard along an arm", P + "response/projection.py", "regular = jnp.abs(along_arm) >= 1e-12", "regular = along_arm < 9.0", L, TDI, "along"),
 ("orbits: light travel times of another link", P + "orbits.py", "self.ltt, link_ind)", "self.ltt, link_ind * 0)", L, TDI, "against_cpp"),
 ("chunks: data box that starts later", P + "wdm/chunked_het.py", "jnp.clip(place, 0, size_t - 1)", "jnp.clip(place[0], 0, size_t - cfg.Nt_sub) + n", L, CHUNK, "inner_products"),
 ("chunks: frequency of the start in all chunks", P + "wdm/chunked_het.py", "jax.lax.stop_gradient(turn / (4.0 * jnp.pi * eps))", "params[cfg.source.f0_index]", L, CHUNK, "inner_products"),
 ("chunks: all computed layers count", P + "wdm/chunked_het.py", "(m >= lowest - cfg.half_width) & (m <= highest + cfg.half_width)", "(m >= 0)", L, CHUNK, "inner_products"),
 ("chunks: noise of the data slot", P + "wdm/chunked_het.py", "slabs.invC[place.invC_row, :, :, row, n]", "slabs.invC[place.data_row, :, :, row, n]", L, CHUNK, "narrow"),
 ("chunks: noise from the first layer of the data", P + "wdm/chunked_het.py", "m - place.invC_min_f", "m - place.data_min_f", L, CHUNK, "narrow"),
 ("chunks: diagonal noise", P + "wdm/chunked_het.py", "else invC * x", "else x", L, CHUNK, "inner_products"),
 ("chunks: phase turned the other way", P + "wdm/fast_inner_heterodyne.py", "jnp.where(even, z.imag, -z.real)", "jnp.where(even, -z.imag, z.real)", L, CHUNK, "inner_products"),
 ("chunks: whole Fourier grid", P + "wdm/fast_inner_heterodyne.py", "k_f0 + jnp.fft.fftfreq", "1 + k_f0 + jnp.fft.fftfreq", L, CHUNK, "one_data_set"),
 ("gradient: twice <h|h>", P + "wdm/chunked_het.py", "return d_h - 0.5 * h_h", "return d_h - 1.0 * h_h", L, CHUNK, "gradient_and"),
 ("second derivatives: of <d|h> only", P + "wdm/chunked_het.py", "jax.jacfwd(jax.jacfwd(_log_like))", "jax.jacfwd(jax.jacfwd(lambda *a: _ll_terms(*a)[0]))", L, CHUNK, "gradient_and or information"),
 ("pair: gradient by the other source", P + "wdm/computation_group.py", "(dh_r[1] - ar[1] - 0.5 * rr[1])", "(dh_r[0] - ar[0] - 0.5 * rr[0])", L, CHUNK, "pair"),
 ("templates: without the factors", P + "wdm/chunked_het.py", "return factor * jnp.where", "return jnp.where", L, CHUNK, "templates"),
 ("batch: the padding is counted", P + "wdm/computation_group.py", "jnp.zeros(size - num_bin)", "jnp.ones(size - num_bin)", L, CHUNK, "templates"),
 ("missing kernel: another error", L + "src/lisatools/chunked_het.py", "        if kernel is None:\n            raise NotImplementedError(", "        if kernel is None:\n            raise AttributeError(", L, CHUNK, "missing"),
 ("array module kept as an attribute", L + "src/lisatools/chunked_het.py", "        self._build_device = _current_device(self.xp)\n", "        self._build_device = _current_device(self.xp)\n        self._np = np\n", L, CHUNK, "copy_computes"),
 ("compiled again for every object", P + "response/base.py", "return type(other) is type(self) and other._key() == self._key()", "return other is self", L, CHUNK, "compiled_once"),
 ("gbgpu: JAX loaded at import", G + "src/gbgpu/__init__.py", 'add_backends["gbgpu_jax"] = _jax_backend', 'import jax\nadd_backends["gbgpu_jax"] = _jax_backend', G, "tests/test_jax_backend.py", "load_jax"),
 ("gbgpu: a C++ method forgotten", G + "src/gbgpu/jax/wdm/computation_group.py", '    "gb_lookup_fill",\n', "", G, "tests/test_jax_backend.py", "method_names"),
 ("gbgpu: source without fddot", G + "src/gbgpu/jax/sources/ucb.py", "            -phi0\n", "            phi0\n", G, "tests/test_jax_backend.py", "inner_products or on_the_fly"),
 ("gbgpu: no stand-in in the table", G + "src/gbgpu/jax/backend.py", "GBTDIonTheFlyWrap=GBTDIonTheFlyWrapJAX,", "GBTDIonTheFlyWrap=GBTDIonTheFlyWrapJAX, get_ll=print,", G, "tests/test_jax_backend.py", "missing"),
 ("gbgpu: example", P + "wdm/chunked_het.py", "return d_h - 0.5 * h_h", "return d_h - 0.6 * h_h", G, "tests/test_jax_backend.py", "example or engine"),
 ("bbhx: time not from t_ref", B + "src/bbhx/jax/sources/sobbh.py", "tc - (t - self.t_ref)", "tc - t", B, "tests/test_jax_backend.py", "amplitude or inner"),
 ("bbhx: signal after the merger", B + "src/bbhx/jax/sources/sobbh.py", "return jnp.where(before, 2.0 * M * eta * x / (params[4] * pc / c), 0.0)", "return 2.0 * M * eta * x / (params[4] * pc / c)", B, "tests/test_jax_backend.py", "amplitude"),
 ("bbhx: a C++ method forgotten", B + "src/bbhx/jax/wrappers.py", '    "sobbh_signal_het_get_ll",\n', "", B, "tests/test_jax_backend.py", "method_names"),
]
bad = 0
for name, path, old, new, where, test, k in CASES:
    text = open(path).read()
    if text.count(old) < 1:
        print("NOT FOUND", name); bad += 1; continue
    open(path, "w").write(text.replace(old, new))
    try:
        out = subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", test, "-k", k], cwd=where, capture_output=True, text=True)
    finally:
        open(path, "w").write(text)
    last = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr[-200:]
    caught = out.returncode == 1 and "failed" in last
    bad += not caught
    print("caught" if caught else "SURVIVED", "|", name, "|", last, flush=True)
print("not caught:", bad)
sys.exit(bad > 0)
