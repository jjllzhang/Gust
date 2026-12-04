# Native BaseFold benchmark baseline

Source: the `basefold-field`, `basefold-code`, and `basefold-pcs` directories from [jjllzhang/basefold-rs](https://github.com/jjllzhang/basefold-rs) at `2cb50f29e0a09258101d26a409eaed2b6f320cc8`. The import commit contains the exact upstream trees. Their upstream workspace declares `MIT OR Apache-2.0`; that revision has no standalone license or notice file. The Gust workspace retains the upstream license metadata for the imported packages.

The `backend_identity` tests retain the upstream BaseFold M127 compatibility fixture. The Goldilocks fixture checks Gust's adapted leaf encoding. Both are correctness fixtures, not security profiles.

The default build uses Gust's Plonky3 Goldilocks and shared `gust-m127` arithmetic. Native challenges retain the upstream power bases `U^3 = 2` and `U^2 = -1`, respectively. **Goldilocks is an adapted native BaseFold leaf encoding:** its base and cubic Merkle payloads use standard little-endian `u64` residues, in ascending coefficient order. `ark_canonical_bytes()` and transcript element serialization still use the legacy Ark Goldilocks Montgomery limbs. M127 encoding is unchanged. New Goldilocks roots feed into Fiat–Shamir, so proof bytes need not match upstream. The `non-prime` feature on `basefold-pcs` enables the preserved binary/Galois-ring paths and their legacy tests; the matched baseline does not enable it.

## Benchmark handoff

1. **Untimed:** Supply the shared code chain to `build_foldable_params` and cache `build_fold_round_precomputation` across trials. Prepare the same logical polynomial in both representations using `monomial_coeffs_from_boolean_eval_table` on the Boolean table in native bit order. The opening point and claim are base-field elements.
2. **Commit:** `commit_top_oracle` encodes the monomial coefficients and builds the top Merkle tree, retaining both for Open.
3. **Open:** `build_commit_artifacts_from_top_oracle_with_evaluations` consumes the retained top oracle and prepared Boolean table and performs the native extension lift. Pass its output to `prove_eval_from_committed_top_oracle`, which constructs the sumcheck equality weights and runs the native prover.
4. **Verify / size:** Call `verify_eval` and report `count_basefold_pcs_eval_proof_fixed_bytes` with `include_version_byte: false`, plus 32 bytes for the commitment root.

The phase API is parameter-agnostic. The matched driver loads the [native parameter presets](../../params/basefold/native.tsv). Setup fills the native inverse-denominator cache in chunks using the existing batch inversion helper, without a full intermediate result vector. Open lends the prepared Boolean table to the native sumcheck constructor instead of cloning it; it still lifts the top codeword inside Open. Neither change alters the proof or transcript.
