"""SPEC §5.7 pinned sampling defaults (hand-computed pins).

lbl.pins is the single source the benchmark modules, validity context rules and
the optimizer time estimate import. These pins hold it to the SPEC §5.7 numbers,
so drift in the leaf turns this red (and the consuming modules follow it).
"""

from lbl.pins import BENCH_DEPTHS, N_GEN, N_PROMPT, REPETITIONS, SERVER_DEPTHS


def test_spec_57_pins():
    # SPEC §5.7: bench depths [0, 4096, 16384, 32768], pp 512 (-p), tg 128 (-n),
    # repetitions 3 (-r); server prompt lengths [512, 2048, 8192, 32768].
    assert BENCH_DEPTHS == (0, 4096, 16384, 32768)
    assert SERVER_DEPTHS == (512, 2048, 8192, 32768)
    assert N_PROMPT == 512
    assert N_GEN == 128
    assert REPETITIONS == 3