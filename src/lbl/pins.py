"""SPEC §5.7 pinned sampling defaults — the single source for the benchmark
modules, the validity context rules and the optimizer time estimate, so the
pinned values cannot drift between copies. Dependency-free leaf (no imports).

Each value is a default, overridable per trial config at the consumption site
(SPEC §5.7: "every one is overridable per experiment").
"""

from __future__ import annotations

# Throughput (llama-bench): context depths -d, prompt tokens -p, generation
# tokens -n, repetitions -r.
BENCH_DEPTHS = (0, 4096, 16384, 32768)
N_PROMPT = 512
N_GEN = 128
REPETITIONS = 3

# Server latency: prompt token lengths (clamped to n_ctx minus the generation
# reserve), then the same repetitions / generation length.
SERVER_DEPTHS = (512, 2048, 8192, 32768)