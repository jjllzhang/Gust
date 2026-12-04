#!/usr/bin/env python3
"""Build the pinned standalone WHIR adapter in Gust's ignored target tree."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT / "target" / "official-whir"
WHIR_REVISION = "83bc41744c994aa182c547d43c73ce3d1f76d04d"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()


def snapshot(source, dest):
    head = git(source, "rev-parse", "HEAD")
    if head != WHIR_REVISION or git(source, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError(f"expected a clean WHIR checkout at {WHIR_REVISION}, got {head}")
    archive = dest.parent / "whir.tar"
    with archive.open("xb") as stream:
        subprocess.run(["git", "-C", source, "archive", head], stdout=stream, check=True)
    dest.mkdir()
    subprocess.run(["tar", "-xf", archive, "-C", dest], check=True)
    return {"revision": head, "archive_sha256": sha256(archive)}


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"pinned source did not match adapter: {old[:100]!r}")
    return text.replace(old, new, 1)


def adapt_whir(dest):
    path = dest / "src/bin/benchmark.rs"
    src = path.read_text()
    src = replace(src, "    security_level: usize,\n\n    #[arg(short = 'p'", """    security_level: usize,

    /// Report the native PCS parameter choice without building or timing a proof.
    #[arg(long)]
    preflight: bool,

    /// Use the Gust Goldilocks fixture stream and a native cubic opening point.
    #[arg(long, requires = "fixture_trial")]
    fixture_seed: Option<String>,

    #[arg(long)]
    fixture_trial: Option<u64>,

    #[arg(short = 'p'""")
    src = replace(src, "    whir_prover_time: Duration,", """    whir_prover_time: Duration,
    whir_commit_time: Duration,
    whir_open_time: Duration,
    whir_workers: usize,
    achieved_security_bits: f64,
    pow_effective: f64,
    pow_schedule: Vec<f64>,
    tree_query_visits: Vec<usize>,
    fixture_message_id: Option<String>,
    fixture_point_stream_id: Option<String>,
    whir_verifier_samples: Vec<Duration>,""")
    src = replace(src, '    std::fs::create_dir_all("outputs").unwrap();\n\n', "")
    src = replace(src, "    let vector = (0..num_coeffs)", """    // Inspect the exact native PCS config used below. The initial-skip gate
    // applies only to LDT and is deliberately not folded into PCS PoW.
    let pcs_config = whir::protocols::whir::Config::<M>::new(1usize << num_variables, &whir_params);
    let mut pow_schedule = vec![f64::from(pcs_config.initial_sumcheck.round_pow().difficulty())];
    for round in &pcs_config.round_configs {
        pow_schedule.push(f64::from(round.pow.difficulty()));
        pow_schedule.push(f64::from(round.sumcheck.round_pow().difficulty()));
    }
    pow_schedule.push(f64::from(pcs_config.final_pow.difficulty()));
    pow_schedule.push(f64::from(pcs_config.final_sumcheck.round_pow().difficulty()));
    let pow_effective = pow_schedule.iter().copied().fold(0.0_f64, f64::max);
    let achieved_security_bits = pcs_config.security_level(1, args.num_evaluations);
    let tree_query_visits = std::iter::once(pcs_config.initial_committer.in_domain_samples())
        .chain(pcs_config.round_configs.iter().map(|r| r.irs_committer.in_domain_samples()))
        .collect::<Vec<_>>();
    let viable = pcs_config.check_max_pow_bits(Bits::new(pow_bits as f64))
        && achieved_security_bits + 1e-8 >= security_level as f64;
    if args.preflight {
        println!("{}", serde_json::json!({
            "status": if viable { "ready" } else { "unsupported" },
            "reason": if viable { "" } else { "native PCS cannot meet requested security within PoW budget" },
            "mu": num_variables, "security_bits": security_level, "pow_requested": pow_bits,
            "pow_effective": pow_effective, "pow_schedule": pow_schedule,
            "achieved_security_bits": achieved_security_bits,
            "pcs_timing": "commit-and-open-v1", "tree_query_visits": tree_query_visits,
            "queries": tree_query_visits.iter().sum::<usize>(), "fixture_adapter": "gust-goldilocks-v1",
        }));
        return;
    }
    assert!(viable, "native PCS configuration does not meet the requested security/PoW");
    assert!(reps > 0);
    std::fs::create_dir_all("outputs").unwrap();

    let vector = (0..num_coeffs)""")
    src = replace(src, "    let vector = (0..num_coeffs).map(M::Source::from).collect::<Vec<_>>();", """    let fixture = args.fixture_seed.as_ref().map(|seed| {
        assert!(matches!(args.field, AvailableFields::Goldilocks3));
        assert_eq!(seed.len(), 64);
        let key = std::array::from_fn(|i| u8::from_str_radix(&seed[2*i..2*i+2], 16).unwrap());
        let stream = |tag: &[u8]| {
            let mut h = blake3::Hasher::new_keyed(&key);
            h.update(b"gust/campaign/fixture/v1");
            h.update(&(tag.len() as u64).to_le_bytes());
            h.update(tag);
            h.update(&args.fixture_trial.unwrap().to_le_bytes());
            h
        };
        (stream(b"message"), stream(b"point"))
    });
    let fixture_message_id = fixture.as_ref().map(|(h, _)| h.finalize().to_hex().to_string());
    let fixture_point_stream_id = fixture.as_ref().map(|(_, h)| h.finalize().to_hex().to_string());
    let vector = if let Some((h, _)) = &fixture {
        let mut tape = h.finalize_xof();
        (0..num_coeffs).map(|_| loop {
            let mut bytes = [0u8; 8];
            tape.fill(&mut bytes);
            let x = u64::from_le_bytes(bytes);
            if x < 0xffff_ffff_0000_0001 { break M::Source::from(x); }
        }).collect::<Vec<_>>()
    } else {
        (0..num_coeffs).map(M::Source::from).collect::<Vec<_>>()
    };""")
    src = replace(src, ".map(|i| vec![M::Target::from(i as u64); num_variables])", """.map(|i| {
                use ark_std::rand::{SeedableRng, rngs::StdRng};
                if let Some((_, h)) = &fixture {
                    let seed = h.clone().update(&(i as u64).to_le_bytes()).finalize();
                    let mut rng = StdRng::from_seed(*seed.as_bytes());
                    (0..num_variables).map(|_| Standard.sample(&mut rng)).collect()
                } else {
                    vec![M::Target::from(i as u64); num_variables]
                }
            })""")
    first = """        whir_verifier_hashes,
    ) = {
        // Run PCS
        use whir::protocols::whir::Config;

        let params = Config::<M>::new(1 << num_variables, &whir_params);
        if !params.check_max_pow_bits(Bits::new(whir_params.pow_bits as f64)) {
            println!("WARN: more PoW bits required than specified.");
        }"""
    src = replace(src, first, """        whir_verifier_hashes,
        whir_verifier_samples,
        whir_commit_time,
        whir_open_time,
    ) = {
        // Run PCS using the same config that passed preflight.
        let params = pcs_config;""")
    src = replace(src, """        let whir_prover_time = Instant::now();

        let vector_buffer = Buffer::from(vector.as_slice());
        let witness = params.commit(&mut prover_state, &[&vector_buffer]);""", """        let vector_buffer = Buffer::from(vector.as_slice());
        let commit_start = Instant::now();
        let witness = params.commit(&mut prover_state, &[&vector_buffer]);
        let open_start = Instant::now();""")
    src = replace(src, """        let whir_prover_time = whir_prover_time.elapsed();
        let proof = prover_state.proof();""", """        let open_end = Instant::now();
        let whir_commit_time = open_start.duration_since(commit_start);
        let whir_open_time = open_end.duration_since(open_start);
        let whir_prover_time = open_end.duration_since(commit_start);
        let proof = prover_state.proof();""")
    src = replace(src, """        let whir_verifier_time = Instant::now();
        for _ in 0..reps {
            let mut verifier_state""", """        let whir_verifier_time = Instant::now();
        let mut samples = Vec::with_capacity(reps);
        for _ in 0..reps {
            let start = Instant::now();
            let mut verifier_state""")
    src = replace(src, """                .unwrap();
        }

        let whir_verifier_time = whir_verifier_time.elapsed();""", """                .unwrap();
            // The native verifier decodes both serialized byte streams and
            // must consume them in full, including the encoded commitment.
            verifier_state.check_eof().unwrap();
            samples.push(start.elapsed());
        }

        let whir_verifier_time = whir_verifier_time.elapsed();""")
    src = replace(src, """            whir_verifier_time,
            whir_verifier_hashes,
        )""", """            whir_verifier_time,
            whir_verifier_hashes,
            samples,
            whir_commit_time,
            whir_open_time,
        )""")
    src = replace(src, """        whir_prover_time,
        whir_argument_size,
        whir_prover_hashes,
        whir_verifier_time,
        whir_verifier_hashes,

        // Whir LDT""", """        whir_prover_time,
        whir_argument_size,
        whir_prover_hashes,
        whir_verifier_time,
        whir_verifier_hashes,
        achieved_security_bits,
        pow_effective,
        pow_schedule,
        tree_query_visits,
        fixture_message_id,
        fixture_point_stream_id,
        whir_verifier_samples,
        whir_commit_time,
        whir_open_time,
        whir_workers: rayon::current_num_threads(),

        // Whir LDT""")
    path.write_text(src)


def build(dest, *args):
    command = ["cargo", *args, "--offline"]
    env = {**os.environ, "CARGO_BUILD_JOBS": "4", "RAYON_NUM_THREADS": "4", "CARGO_TARGET_DIR": str(dest / "target")}
    # Avoid inheriting a caller's driver flags or target destination.
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    env["RUSTFLAGS"] = "-C target-cpu=native"
    subprocess.run(command, cwd=dest, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whir-source", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="fresh directory under Gust/target")
    args = parser.parse_args()
    dest = args.dest.resolve()
    if not dest.is_relative_to(ROOT / "target") or dest == ROOT / "target":
        parser.error("scratch directory must be a new subdirectory of Gust/target")
    dest.mkdir(parents=True, exist_ok=False)
    official = dest / "source"
    provenance = snapshot(args.whir_source.resolve(), official)
    adapt_whir(official)
    build(official, "build", "--release", "--locked", "--features", "parallel", "--bin", "benchmark")
    binary = official / "target" / "release" / "benchmark"
    provenance.update(binary=str(binary.relative_to(dest)), binary_sha256=sha256(binary),
                      lock_sha256=sha256(official / "Cargo.lock"))
    provenance["adapter_sha256"] = sha256(Path(__file__))
    provenance["rustc"] = subprocess.check_output(["rustc", "-Vv"], text=True)
    (dest / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
