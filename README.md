# Gust

Gust is a Rust prototype for multilinear polynomial commitments.
It supports Goldilocks, Mersenne-127, the prime field of order `2^64 - 59`,
and binary Add-RS over a tower with GF(2^64) or GF(2^128) input symbols
and GF(2^128) challenges.

## Build and test

Use a current stable Rust toolchain. Run these commands from the repository root:

```sh
cargo build --release --locked --bin benchmark
cargo test --workspace --release --locked
```

## Benchmark

The CLI runs one configuration at a time. `--preflight` prints the selected
parameters without producing a proof. `--run` commits, opens, and verifies,
then prints per-trial CSV.

```sh
target/release/benchmark --help
target/release/benchmark --preflight --mu 24 --field goldilocks

SEED=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
target/release/benchmark --run --mu 20 --field goldilocks --threads 4 \
  --warmup 0 --trials 1 --reps 1 --seed "$SEED"
```

The last command is a small correctness smoke run. Use `--backend` and
`--field` to select other implementations, and check availability at the
chosen size with `--preflight`. Some large profiles allocate substantial
setup tables. Use `--threads` to limit Rayon workers.

### BF128 Add-RS

Select the full-width input profile with `--backend gust --field binary128`.
Certified presets are available at `--mu 24`, `26`, and `28`, with
`--rate inflated` (default) or `--rate fixed` (no inflation). These presets
use zero proof of work and target 100-bit ideal interactive soundness for
two openings, including setup. This is not a concrete Fiat–Shamir bound.
See [`params/profiles/runtime/Add-RS-BF128/`](params/profiles/runtime/Add-RS-BF128/)
for the runtime parameters and error receipts.

```sh
target/release/benchmark --preflight --mu 24 --field binary128
target/release/benchmark --run --mu 24 --field binary128 --rate fixed \
  --seed "$SEED" --threads 32 --trials 1 --warmup 0 --trial-index 1 --reps 101 \
  --paired-verify-json verify.jsonl --swap-verify-order
```

Use a 64-digit lowercase hexadecimal seed. The seed and trial index select
the input and point deterministically. `--paired-verify-json` is optional:
it writes raw nanosecond samples and medians for one worker and the configured
`--threads` (at least two), using the same decoded proof and commitment. Each
pool warms once before sequential Verify calls. Timing includes work scheduled
inside Verify but excludes entering the pool, decoding, warmup and result
checks. With `--swap-verify-order`, the configured pool goes first on odd
trials; otherwise the one-worker pool always goes first. The JSONL output
path must not exist. The normal CSV is still emitted; with the paired option
its Verify column reports the configured-pool median. Without the option,
verification uses the benchmark's usual pool and timing boundary.

Parameter presets are in [`params/`](params/). The workspace includes
[BaseFold](baselines/basefold/) and [HyperFold](baselines/hyperfold/) adapters
([HyperFold upstream](https://github.com/jjllzhang/HyperFold)),
and the `p3-whir` backend uses the pinned Plonky3 WHIR implementation. For the
standalone [WHIR implementation](https://github.com/jjllzhang/whir),
[`scripts/prepare_baselines.py`](scripts/prepare_baselines.py) builds a benchmark
adapter from a clean checkout at `83bc41744c994aa182c547d43c73ce3d1f76d04d`.
Pass the checkout using `--whir-source`. For the proximity analysis used by
foldable codes, see the [public MCA reference](https://doi.org/10.4230/LIPIcs.CCC.2026.24).
