"""All ranks of a FakeWorld are threads of one process: one may read the store while another writes."""

import threading
import time

import h5py
import pytest

from lisatools.globalfit.hdfbackend import GFHDFBackend, ModuleSubBackend, _SharedFile


@pytest.fixture
def store(tmp_path):
    path = str(tmp_path / "store.h5")
    with h5py.File(path, "w") as file:
        file.create_group("global_fit")
    return path


def test_it_waits_for_a_short_read_of_another_thread(store):
    opened = threading.Event()

    def read():
        with h5py.File(store, "r"):
            opened.set()
            time.sleep(0.3)

    reader = threading.Thread(target=read)
    reader.start()
    opened.wait()
    with GFHDFBackend(store).open("a") as file:
        assert file.mode == "r+"
    reader.join()
    assert issubclass(ModuleSubBackend, _SharedFile)


def test_a_reader_that_stays_is_an_error(store, monkeypatch):
    monkeypatch.setattr(_SharedFile, "_WAIT_FOR_THREADS", 0.1)
    with h5py.File(store, "r"), pytest.raises(OSError, match="already open"):
        GFHDFBackend(store).open("a")


def test_another_error_is_raised_at_once(tmp_path):
    start = time.monotonic()
    with pytest.raises(OSError):
        GFHDFBackend(str(tmp_path / "missing.h5")).open()
    assert time.monotonic() - start < 1
