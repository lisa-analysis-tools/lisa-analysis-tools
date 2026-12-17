"""``CardSnapshot`` with the main process on two cards: one split per card, one worker per card, each worker
reading its card's residuals and noise in place (CUDA IPC). Checks that both cards' arrays are exported while
the main process's current card is the first, that the workers' likelihoods equal the main process's on both
cards, that the main arrays stay unchanged, that an in-place change on one card is seen after the reload, and
that the workers hold the same after every release. Small arrays (the stub container of
``tests/test_aca_cpp_likelihood_backend``): the memory on each card is the CUDA contexts, ~0.5 GiB per process.

    PYTHONPATH=gf_dev/card_workers/wt_site python gf_dev/card_workers/snapshot_two_cards_check.py <card>,<card>
"""

import os
import sys

# Only the two cards are visible, set before lisatools (which starts CUDA) is imported. Only in the main
# process: the spawned workers import this file again and must keep the one card the pool gave them.
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else "6,7"
import subprocess

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # for tests/
from lisatools.domains import STFTSettings
from lisatools.utils.cardsnapshot import CardSnapshot, _card_spec
from lisatools.utils.cardworkers import CardWorkerPool
from tests import test_aca_cpp_likelihood_backend as aca_tests
from tests.test_cardsnapshot import op_likelihood_on_card

NUM_ACS, CARDS = 8, (0, 1)  # four containers per card


def host_on_cards(cupy, maker):
    data, invC, d_d = maker._make_host(num_acs=NUM_ACS, num_splits=len(CARDS), seed=1)._raw
    settings = STFTSettings(
        t0=0.0, dt=maker.DT, df=maker.DF, NT=maker.NT, NF=maker.NFREQ + 1,
        min_freq=maker.DF, max_freq=maker.NFREQ * maker.DF, force_backend="cuda12x",
    )
    host = aca_tests._ACSHost(settings, data, invC, d_d, nchannels=maker.NCH, num_splits=len(CARDS),
                              data_dtype=complex)
    host.gpus, host.xp = list(CARDS), cupy
    for split, card in enumerate(CARDS):
        with cupy.cuda.Device(card):
            cupy.empty(1 << 20, dtype=cupy.uint8)  # freed at once: the arrays are cut from it
            host.linear_data_arr[split] = cupy.asarray(host.linear_data_arr[split])
            host.linear_psd_arr[split] = cupy.asarray(host.linear_psd_arr[split])
    host._ensure_cpp_splits()
    return host


def batches(maker):
    per = NUM_ACS // len(CARDS)
    out = []
    for split in range(len(CARDS)):
        _, template, start_freqs, start_times = maker._batch(per, nb=2 * per, seed=7 + split)
        out.append((np.tile(np.arange(per, dtype=np.int32), 2), template, start_freqs, start_times))
    return out


def main_likelihoods(cupy, host, per_split):
    out = []
    for split, (index, template, sf, st) in enumerate(per_split):
        with cupy.cuda.Device(CARDS[split]):
            args = [cupy.asarray(a) for a in (index, index, template, sf, st)]
            out.append(cupy.asnumpy(host.cpp_split(split).compute_signal_likelihood(*args)))
    return out


def card_memory(pids):
    text = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout
    rows = [line.split(", ") for line in text.strip().splitlines()]
    return [(int(p), bus, int(m)) for p, bus, m in rows if int(p) in pids]


def main():
    import cupy

    assert cupy.cuda.runtime.getDeviceCount() == 2, "give exactly two cards, e.g. 6,7"
    from lisatools.domaincomputation import STFTComputationGroup

    def no_noise_model(self):
        # as the workers' snapshot strategy: the stub orbits cannot be copied to a second card, and the
        # signal likelihood reads the arrays only
        self._orbits = None
        self._sensitivity_backend = None

    STFTComputationGroup.build_cpp_objects = no_noise_model
    maker = aca_tests.TestSTFTForwarderRealKernel()
    host = host_on_cards(cupy, maker)
    pool = CardWorkerPool(gpus=list(CARDS), initializer=None)  # the pool checks each worker's PCI bus
    snapshot = CardSnapshot(pool, host)
    try:
        cupy.cuda.Device(0).use()
        specs = [(_card_spec(host.linear_data_arr[s]), _card_spec(host.linear_psd_arr[s])) for s in range(2)]
        print("current device after exporting both cards' arrays:", cupy.cuda.Device().id)
        for s, (d, n) in enumerate(specs):
            print(f"split {s} (card {host.linear_data_arr[s].device.id}): data and noise in one allocation "
                  f"{d[1] == n[1]}, offsets {d[2]} / {n[2]}")
        print("handles of the two cards differ:", specs[0][0][1] != specs[1][0][1])

        before = [cupy.asnumpy(a) for a in host.linear_data_arr + host.linear_psd_arr]
        per_split = batches(maker)
        snapshot.load_noise()
        snapshot.load_residuals()
        print("current device after the loads:", cupy.cuda.Device().id)
        ours = main_likelihoods(cupy, host, per_split)
        theirs = pool.run(op_likelihood_on_card, [(snapshot.name, *b) for b in per_split])
        print("workers identical to the main process per card:",
              [bool(np.array_equal(t, o)) for t, o in zip(theirs, ours)],
              "| spread", [float(np.ptp(o)) for o in ours])
        after = [cupy.asnumpy(a) for a in host.linear_data_arr + host.linear_psd_arr]
        print("main arrays unchanged by the workers:", all(np.array_equal(a, b) for a, b in zip(before, after)))
        pids = {os.getpid(), *(info["pid"] for info in pool.worker_info)}
        print("card memory (pid, bus, MiB):", card_memory(pids), f"(main pid {os.getpid()})")

        # the main process changes the second card's residuals in place, as between leaves
        with cupy.cuda.Device(CARDS[1]):
            host.linear_data_arr[1] *= 1.5
            host.cpp_split(1).d_d = host.cpp_split(1).d_d * 2.25
        snapshot.load_residuals()
        ours2 = main_likelihoods(cupy, host, per_split)
        theirs2 = pool.run(op_likelihood_on_card, [(snapshot.name, *b) for b in per_split])
        print("after an in-place change on card 1: identical", [bool(np.array_equal(t, o)) for t, o in zip(theirs2, ours2)],
              "| card 0 unchanged", bool(np.array_equal(theirs2[0], theirs[0])),
              "| card 1 changed", not np.array_equal(theirs2[1], theirs[1]))

        held = [snapshot.release()]
        for _ in range(2):  # two more blocks
            snapshot.load_noise()
            snapshot.load_residuals()
            again = pool.run(op_likelihood_on_card, [(snapshot.name, *b) for b in per_split])
            assert all(np.array_equal(t, o) for t, o in zip(again, ours2))
            held.append(snapshot.release())
        print("pool bytes held after each release, per worker:", held, "| same every block:", held[0] == held[1] == held[2])
    finally:
        snapshot.release()
        pool.close()
    print("DONE")


if __name__ == "__main__":
    main()
