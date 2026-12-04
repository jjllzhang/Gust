//! Single-configuration benchmark driver with untimed parameter preflight.

use std::{
    fs::{self, File},
    io::{self, Write},
    num::NonZeroUsize,
    path::PathBuf,
    time::{Duration, Instant},
};

use clap::{Parser, ValueEnum};
use gust::{
    benchmark_fixture::{fixture, parse_case_seed},
    fields::{
        BinaryField64, BinaryField128, Fp64, Fp64Quad, GoldExt2, Goldilocks, Mersenne127, Sample,
    },
    gust::{
        Binary128AddRs, Commitment, OpenTimings, Pcs, Proof, SetupIds, Variant, Verification,
        VerifyMode,
    },
    params::{Ledger, Profile, Rate, TERMINAL_K},
    profiles::{self, Code as ProfileCode},
    whir::{self, WhirBench, median_verify},
};
use p3_field::{BasedVectorSpace, ExtensionField, Field as P3Field};
use serde_json::json;

#[path = "benchmark/basefold.rs"]
mod basefold;
#[path = "benchmark/hyperfold.rs"]
mod hyperfold;
#[path = "benchmark/johnson.rs"]
mod johnson;
#[path = "benchmark/profiles.rs"]
mod profile_preflight;

#[derive(Clone, Copy, ValueEnum)]
enum Backend {
    Gust,
    GustHfcRs,
    P3Whir,
    Hyperfold,
    Basefold,
    GustBasefold,
}

impl Backend {
    fn is_basefold_pair(self) -> bool {
        matches!(self, Self::Basefold | Self::GustBasefold)
    }
}
#[derive(Clone, Copy, ValueEnum)]
enum Field {
    Goldilocks,
    P64,
    M127,
    Binary64,
    Binary128,
}
#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Strategy {
    Gust,
    Reencode,
}
#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Mode {
    Dedup,
    Naive,
}
#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum RateArg {
    Inflated,
    Fixed,
}

#[derive(Parser)]
#[command(about = "Gust polynomial commitment benchmark")]
struct Args {
    #[arg(long, value_enum, default_value = "gust")]
    backend: Backend,
    #[arg(short = 'f', long, value_enum, default_value = "goldilocks")]
    field: Field,
    /// Number of variables in a frozen profile.
    #[arg(short = 'd', long, visible_alias = "num-variables")]
    mu: usize,
    #[arg(long, value_enum, default_value = "gust")]
    variant: Strategy,
    #[arg(long, value_enum, default_value = "dedup")]
    verify_mode: Mode,
    #[arg(long, value_enum, default_value = "inflated")]
    rate: RateArg,
    #[arg(short = 'p', long, visible_alias = "pow-bits", default_value_t = 0)]
    pow: usize,
    /// Number of recorded trials (positive).
    #[arg(long, default_value_t = 3)]
    trials: usize,
    /// Number of warmup trials before recording.
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    /// Number of Rayon workers for this run (positive).
    #[arg(long, default_value_t = 32)]
    threads: usize,
    /// Complete verifier invocations per trial; report their median.
    #[arg(long, default_value = "10")]
    reps: NonZeroUsize,
    /// Validate benchmark parameters without timing.
    #[arg(long, conflicts_with = "run")]
    preflight: bool,
    /// Also check actual paired fixed-rate μ24 commitments without timing or opening.
    #[arg(long, requires_all = ["preflight", "seed"])]
    check_fixed_rate_commitment: bool,
    /// Commit, open, and verify, then emit per-trial CSV.
    #[arg(long, requires = "seed")]
    run: bool,
    /// Public setup and fixture seed for this field and size.
    #[arg(long, value_parser = seed)]
    seed: Option<SeedArg>,
    #[arg(long, requires = "run", hide = true)]
    fixture_receipts: Option<PathBuf>,
    /// BF128-only: mark a timing row as a developer smoke, not a formal sample.
    #[arg(long, requires = "run")]
    developer_smoke: bool,
    /// BF128-only fixture trial index (each process emits one row).
    #[arg(long, requires = "run")]
    trial_index: Option<u64>,
    /// BF128-only: instrument the phases inside Open (off by default).
    #[arg(long, requires = "run")]
    profile_open: bool,
    /// BF128-only: write paired 1-worker / --threads Verify samples to a new JSONL file.
    /// Each sample is timed inside its pool, excluding install, decoding and warmup.
    #[arg(long, requires = "run")]
    paired_verify_json: Option<PathBuf>,
    /// Run the configured pool first on odd fixture trials (default: 1 worker first).
    #[arg(long, requires = "paired_verify_json")]
    swap_verify_order: bool,
    /// Use the historical ledger and native protocol variants.
    #[arg(long)]
    legacy: bool,
}

impl Field {
    fn label(self) -> &'static str {
        match self {
            Self::Goldilocks => "goldilocks",
            Self::P64 => "p64",
            Self::M127 => "M127",
            Self::Binary64 => "binary64",
            Self::Binary128 => "binary128",
        }
    }
    fn code(self) -> &'static str {
        match self {
            Self::Goldilocks => "rs",
            Self::Binary64 | Self::Binary128 => "add-rs",
            _ => "p8qa",
        }
    }
}

impl Args {
    fn profile_code(&self) -> Option<ProfileCode> {
        if self.legacy || !matches!(self.mu, 24 | 26 | 28) {
            return None;
        }
        match (self.backend, self.field) {
            (Backend::Gust, Field::Goldilocks) => Some(ProfileCode::GoldRs),
            (Backend::GustHfcRs, Field::Goldilocks) => Some(ProfileCode::GoldHfcRs),
            (Backend::Gust, Field::M127) => Some(ProfileCode::M127HfcQa),
            (Backend::Gust, Field::Binary64) => Some(ProfileCode::AddRs),
            (Backend::Gust, Field::Binary128) => Some(ProfileCode::AddRs128),
            (Backend::GustBasefold, Field::M127) => Some(ProfileCode::M127BaseFold),
            _ => None,
        }
    }

    fn seed_bytes(&self) -> Option<[u8; 32]> {
        self.seed.map(|s| s.bytes)
    }

    fn binary128(&self) -> bool {
        matches!(self.field, Field::Binary128)
    }

    fn rate(&self) -> Rate {
        match self.rate {
            RateArg::Inflated => Rate::Inflated,
            RateArg::Fixed => Rate::Fixed,
        }
    }
    fn variant(&self) -> Variant {
        match self.variant {
            Strategy::Gust => Variant::Gust,
            Strategy::Reencode => Variant::Reencode,
        }
    }
    fn mode(&self) -> VerifyMode {
        match self.verify_mode {
            Mode::Dedup => VerifyMode::Dedup,
            Mode::Naive => VerifyMode::Naive,
        }
    }
}

#[derive(Clone, Copy)]
struct SeedArg {
    bytes: [u8; 32],
    lowercase: bool,
}

fn seed(hex: &str) -> Result<SeedArg, String> {
    // Legacy CLI rows also accepted uppercase seeds; BF128 checks lowercase.
    let lower = hex.to_ascii_lowercase();
    Ok(SeedArg {
        bytes: parse_case_seed(&lower)?,
        lowercase: hex == lower,
    })
}

fn trial_fixture<F: P3Field, E: BasedVectorSpace<F>, M>(
    seed: &[u8; 32],
    mu: usize,
    trial: u64,
    sample_base: impl Fn(&mut blake3::OutputReader) -> M,
    sample_extension: impl Fn(&mut blake3::OutputReader) -> E,
    receipts: Option<&mut File>,
) -> io::Result<(Vec<M>, Vec<E>)> {
    let message_stream = fixture(seed, b"message", trial);
    let point_stream = fixture(seed, b"point", trial);
    let mut tape = message_stream.finalize_xof();
    let message = (0..1 << mu).map(|_| sample_base(&mut tape)).collect();
    let mut tape = point_stream.finalize_xof();
    let point: Vec<_> = (0..mu).map(|_| sample_extension(&mut tape)).collect();
    if let Some(file) = receipts {
        let mut point_hash = blake3::Hasher::new();
        point_hash.update(b"gust/campaign/point/fixed-le/v2");
        point_hash.update(&(mu as u64).to_le_bytes());
        point_hash.update(&(E::DIMENSION as u64).to_le_bytes());
        for z in &point {
            for limb in z.as_basis_coefficients_slice() {
                point_hash.update(&limb.into_bytes().into_iter().collect::<Vec<_>>());
            }
        }
        writeln!(
            file,
            "{}",
            json!({
                "trial": trial, "message_id": message_stream.finalize().to_hex().as_str(),
                "point_stream_id": point_stream.finalize().to_hex().as_str(),
                "point_id": point_hash.finalize().to_hex().as_str(), "extension_degree": E::DIMENSION,
            })
        )?;
    }
    Ok((message, point))
}

const HEADER: &str = "backend,field,code,mu,rate,variant,verify_mode,trial,warmup,workers,security_bits,pow_requested,pow_effective,pow_schedule,setup_lifecycle,pp_setup_ms,pp_bytes,commit_ms,open_ms,prove_ms,verify_ms,proof_bytes,peak_rss_mib,queries_total,verify_hashes,beep_ms,fold_ms,decompose_ms,parity_ms,merkle_ms,ood_ms,weights_ms,open_rows_ms,setup_id,native_chain_id,top_commitment,public_commitment,proof_blake3,commitment_bytes,query_unit,tree_query_visits,distinct_tree_rows,source_sha";
const BF128_COLUMNS: &str = "challenge_field,code_coefficient_field,parity_coefficient_field,first_leaf_symbol_bytes,terminal_elements,terminal_bytes,certification,timing_status,security_scope,opening_repetitions,verify_repetitions,message_id,point_stream_id";
const SOURCE_SHA: &str = match option_env!("GUST_SOURCE_SHA") {
    Some(sha) => sha,
    None => "unbound-local-build",
};

struct Metrics {
    process_setup: Option<Duration>,
    table_bytes: Option<usize>,
    commit: Duration,
    open: Duration,
    verify: Duration,
    proof_bytes: usize,
    commitment_bytes: usize,
    query_unit: &'static str,
    tree_visits: Vec<usize>,
    distinct_tree_rows: Vec<usize>,
    hashes: Option<usize>,
    queries: usize,
    pow_effective: usize,
    pow_schedule: String,
    parts: Option<OpenTimings>,
    setup_id: String,
    native_chain_id: String,
    top_commitment: String,
    public_commitment: String,
    proof_digest: String,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn ms(t: Duration) -> String {
    format!("{:.6}", t.as_secs_f64() * 1000.0)
}

fn rss() -> String {
    // Keep the CSV column, even on hosts without Linux's peak-RSS counter.
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status.lines().find_map(|line| {
                let rest = line.strip_prefix("VmHWM:")?;
                Some(format!(
                    "{:.6}",
                    rest.split_whitespace().next()?.parse::<f64>().ok()? / 1024.0
                ))
            })
        })
        .unwrap_or_default()
}

fn pipe_list(xs: Vec<usize>) -> String {
    xs.into_iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join("|")
}

fn emit(args: &Args, trial: u64, m: Metrics) {
    let backend = match args.backend {
        Backend::Gust => "gust",
        Backend::GustHfcRs => "gust-hfc-rs",
        Backend::P3Whir => "p3-whir",
        Backend::Hyperfold => "hyperfold",
        Backend::Basefold => "basefold",
        Backend::GustBasefold => "gust-basefold",
    };
    let variant = match args.variant {
        Strategy::Gust => "gust",
        Strategy::Reencode => "reencode",
    };
    let mode = match args.verify_mode {
        Mode::Dedup => "dedup",
        Mode::Naive => "naive",
    };
    let rate = match args.rate {
        RateArg::Inflated => "inflated",
        RateArg::Fixed => "fixed",
    };
    let (code, rate, variant, mode) = match args.backend {
        Backend::Hyperfold => (
            hyperfold::code(args.field),
            "native",
            if args.legacy {
                "p8-r8-c2"
            } else {
                "raw-interleaved-column"
            },
            "native",
        ),
        Backend::GustHfcRs => ("hfc-rs", rate, variant, mode),
        Backend::Basefold => ("basefold", "fixed", "native", "native"),
        Backend::GustBasefold => ("basefold", rate, variant, mode),
        _ => (args.field.code(), rate, variant, mode),
    };
    let mut row = vec![
        backend.into(),
        args.field.label().into(),
        code.into(),
        args.mu.to_string(),
        rate.into(),
        variant.into(),
        mode.into(),
        trial.to_string(),
        usize::from(if args.binary128() {
            trial == 0
        } else {
            trial < args.warmup as u64
        })
        .to_string(),
        rayon::current_num_threads().to_string(),
        if args.binary128() {
            profiles::ADD_RS128_SECURITY_BITS.to_string()
        } else {
            whir::SECURITY_BITS.to_string()
        },
        args.pow.to_string(),
        m.pow_effective.to_string(),
        m.pow_schedule,
        "once-per-process".into(),
        m.process_setup.map_or_else(String::new, ms),
        m.table_bytes.map_or_else(String::new, |n| n.to_string()),
        ms(m.commit),
        ms(m.open),
        ms(m.commit + m.open),
        ms(m.verify),
        m.proof_bytes.to_string(),
        rss(),
        m.queries.to_string(),
        m.hashes.map_or_else(String::new, |n| n.to_string()),
    ];
    if let Some(p) = m.parts {
        row.extend(
            [
                p.beep,
                p.fold,
                p.decompose,
                p.parity,
                p.merkle,
                p.ood,
                p.weights,
                p.open_rows,
            ]
            .map(ms),
        );
    } else {
        row.extend((0..8).map(|_| String::new()));
    }
    row.extend([
        m.setup_id,
        m.native_chain_id,
        m.top_commitment,
        m.public_commitment,
        m.proof_digest,
        m.commitment_bytes.to_string(),
        m.query_unit.into(),
        pipe_list(m.tree_visits),
        pipe_list(m.distinct_tree_rows),
        SOURCE_SHA.into(),
    ]);
    if args.binary128() {
        let seed = args.seed_bytes().unwrap();
        row.extend([
            "binary128".into(),
            "binary64".into(),
            "binary128".into(),
            "16".into(),
            TERMINAL_K.to_string(),
            (TERMINAL_K * 16).to_string(),
            profiles::ADD_RS128_STATUS.into(),
            if args.developer_smoke {
                "developer-only"
            } else {
                "campaign"
            }
            .into(),
            ProfileCode::AddRs128.security().into(),
            "1".into(),
            args.reps.to_string(),
            fixture(&seed, b"message", trial)
                .finalize()
                .to_hex()
                .to_string(),
            fixture(&seed, b"point", trial)
                .finalize()
                .to_hex()
                .to_string(),
        ]);
    }
    println!("{}", row.join(","));
    io::stdout().flush().unwrap();
}

fn run_gust<F, E, C>(
    args: &Args,
    setup: impl Fn(usize, &[u8; 32], Rate) -> Pcs<F, E, C>,
) -> io::Result<()>
where
    C: Sample,
    F: Sample + ExtensionField<C>,
    E: Sample + ExtensionField<F> + ExtensionField<C>,
{
    let seed = &args.seed_bytes().unwrap();
    let receipts = args
        .fixture_receipts
        .as_ref()
        .map(File::create_new)
        .transpose()?;
    let start = Instant::now();
    let pcs = setup(args.mu, seed, args.rate());
    run_prepared_gust(args, pcs, start.elapsed(), receipts, E::sample)
}

/// Time two groups of sequential calls on the same already-decoded objects. The
/// prover's global pool is idle; these two dedicated verifier pools are reused.
fn paired_verify<E: Sample>(
    args: &Args,
    trial: u64,
    expected_visits: &[usize],
    verify: impl Fn(&mut [usize]) -> Option<Verification<E>> + Sync,
) -> io::Result<(Duration, usize, serde_json::Value)> {
    let make_pool = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(io::Error::other)
    };
    let serial = make_pool(1)?;
    let configured = make_pool(args.threads)?;
    let order = if args.swap_verify_order && trial % 2 != 0 {
        [&configured, &serial]
    } else {
        [&serial, &configured]
    };
    let queries = expected_visits.iter().sum::<usize>();
    let mut reference: Option<Verification<E>> = None;
    let mut check = |got: Verification<E>, visits: &[usize]| {
        assert_eq!(visits, expected_visits);
        assert_eq!(got.queries, queries);
        if let Some(want) = &reference {
            assert_eq!(got.transcript, want.transcript);
            assert_eq!(got.hashes, want.hashes);
            assert_eq!(got.terminal_weights, want.terminal_weights);
        } else {
            reference = Some(got);
        }
    };
    let mut visits = vec![0; expected_visits.len()];
    let mut records = Vec::with_capacity(2);
    let mut configured_median = Duration::ZERO;
    for pool in order {
        let workers = pool.current_num_threads();
        pool.broadcast(|_| ());
        let mut times = Vec::with_capacity(args.reps.get());
        // Enter each pool once. Its outer dispatch is never timed, but any
        // scheduling performed inside Verify is part of each measurement.
        pool.install(|| {
            visits.fill(0);
            check(verify(&mut visits).expect("warmup Verify"), &visits);
            for _ in 0..args.reps.get() {
                visits.fill(0);
                let start = Instant::now();
                let result = verify(&mut visits);
                let elapsed = start.elapsed();
                check(result.expect("completed paired Verify"), &visits);
                times.push(elapsed);
            }
        });
        let samples_ns: Vec<_> = times.iter().map(|d| d.as_nanos() as u64).collect();
        let median = median_verify(&mut times);
        if workers == args.threads {
            configured_median = median;
        }
        records.push(json!({
            "workers": workers, "samples_ns": samples_ns, "median_ns": median.as_nanos() as u64,
        }));
    }
    let reference = reference.expect("paired Verify warmups produced results");
    Ok((
        configured_median,
        reference.hashes,
        json!({
            "timing_boundary": "inside_pool_install_decoded_verify",
            "runs": records, "transcript": hex(&reference.transcript),
        }),
    ))
}

#[cfg(test)]
mod paired_verify_tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn paired_verify_warms_pools_and_runs_in_trial_order() {
        let args = Args::try_parse_from([
            "benchmark",
            "--field",
            "binary128",
            "--mu",
            "24",
            "--run",
            "--seed",
            &"00".repeat(32),
            "--threads",
            "2",
            "--reps",
            "3",
            "--paired-verify-json",
            "unused.jsonl",
            "--swap-verify-order",
        ])
        .unwrap();
        let actual = Mutex::new(Vec::new());
        let (median, hashes, record) = paired_verify::<BinaryField128>(&args, 1, &[7], |visits| {
            actual.lock().unwrap().push(rayon::current_num_threads());
            visits[0] = 7;
            Some(Verification {
                transcript: [42; 32],
                terminal_weights: Vec::new(),
                hashes: 11,
                queries: 7,
            })
        })
        .unwrap();
        // Each pool warms immediately before its three sequential timed calls.
        assert_eq!(actual.into_inner().unwrap(), [2, 2, 2, 2, 1, 1, 1, 1]);
        assert_eq!(
            record["timing_boundary"],
            "inside_pool_install_decoded_verify"
        );
        assert_eq!(hashes, 11);
        assert_eq!(record["runs"][0]["median_ns"], median.as_nanos() as u64);
        for run in record["runs"].as_array().unwrap() {
            assert_eq!(run["samples_ns"].as_array().unwrap().len(), 3);
        }
    }
}

fn run_prepared_gust<F, E, C, P>(
    args: &Args,
    pcs: Pcs<F, E, C>,
    setup: Duration,
    mut receipts: Option<File>,
    sample_point: impl Fn(&mut blake3::OutputReader) -> P,
) -> io::Result<()>
where
    C: Sample,
    F: Sample + ExtensionField<C>,
    E: Sample + ExtensionField<F> + ExtensionField<C>,
    P: BasedVectorSpace<F> + Into<E>,
{
    let seed = &args.seed_bytes().unwrap();
    let table_bytes = pcs.table_bytes();
    let binary128 = args.binary128();
    let profile_open = !binary128 || args.profile_open;
    let mut paired_output = args
        .paired_verify_json
        .as_ref()
        .map(File::create_new)
        .transpose()?;
    if binary128 {
        assert_eq!((F::NUM_BYTES, E::NUM_BYTES), (16, 16));
    }
    // Legacy rows reuse setup/caches. BF128 has a fresh process per trial.
    let trials = if binary128 {
        let trial = args.trial_index.unwrap_or(0);
        trial..=trial
    } else {
        0..=(args.warmup + args.trials - 1) as u64
    };
    for trial in trials {
        let (msg, point) = trial_fixture(
            seed,
            args.mu,
            trial,
            F::sample,
            &sample_point,
            receipts.as_mut(),
        )?;
        let point: Vec<E> = point.into_iter().map(Into::into).collect();
        let claim = pcs.evaluate(&msg, &point);
        let start = Instant::now();
        let (commitment, data) = pcs.commit(msg);
        let commit = start.elapsed();
        let mut parts = OpenTimings::default();
        let start = Instant::now();
        let (proof, transcript) = if profile_open {
            pcs.open_profiled(&data, &point, claim, args.variant(), &mut parts)
        } else {
            pcs.open(&data, &point, claim, args.variant())
        };
        let open = start.elapsed();
        let wire = proof.to_bytes();
        let commitment_wire = commitment.to_bytes();
        let decoded = Proof::<F, E>::from_bytes(&wire).unwrap();
        let commitment =
            Commitment::from_bytes(&commitment_wire, pcs.profile().commit_points).unwrap();
        assert_eq!(commitment_wire, commitment.to_bytes());
        assert_eq!(wire, decoded.to_bytes());
        assert_eq!(decoded.terminal_message().len(), TERMINAL_K);
        if binary128 {
            let terminal_payload = decoded
                .terminal_message()
                .iter()
                .flat_map(|x| x.into_bytes());
            assert!(
                terminal_payload.eq(wire[wire.len() - TERMINAL_K * E::NUM_BYTES..]
                    .iter()
                    .copied())
            );
            assert_eq!(commitment_wire.len(), 48);
        }
        let mut wire_hash = blake3::Hasher::new();
        wire_hash.update(&commitment_wire);
        wire_hash.update(&wire);
        let expected_visits: Vec<_> = pcs.profile().stages.iter().map(|s| s.queries).collect();
        let queries = expected_visits.iter().sum();
        let mut tree_visits = if binary128 {
            vec![0; expected_visits.len()]
        } else {
            Vec::new()
        };
        let (verify_time, hashes) = if let Some(file) = paired_output.as_mut() {
            let (time, hashes, mut record) =
                paired_verify(args, trial, &expected_visits, |visits| {
                    pcs.verify_with_query_visits(
                        &commitment,
                        &point,
                        claim,
                        &decoded,
                        args.mode(),
                        visits,
                    )
                })?;
            assert_eq!(record["transcript"], hex(&transcript));
            tree_visits.copy_from_slice(&expected_visits);
            record["fixture"] = json!({
                "message_id": fixture(seed, b"message", trial).finalize().to_hex().as_str(),
                "point_stream_id": fixture(seed, b"point", trial).finalize().to_hex().as_str(),
            });
            record["receipt"] = json!({
                "source_sha": SOURCE_SHA, "field": args.field.label(), "mu": args.mu, "trial": trial,
                "rate": if args.rate == RateArg::Fixed { "fixed" } else { "inflated" },
                "verify_mode": "dedup", "setup_id": hex(&pcs.setup_id()),
                "proof_blake3": wire_hash.finalize().to_hex().as_str(),
                "public_commitment": hex(&commitment_wire),
                "commitment_bytes": commitment_wire.len(), "proof_bytes": wire.len(),
                "queries_total": queries, "tree_query_visits": tree_visits,
                "distinct_tree_rows": decoded.opened_rows(), "verify_hashes": hashes,
                "verify_repetitions": args.reps.get(), "pow_effective": 0, "pow_schedule": "0",
                "pow_requested": args.pow, "security_bits": profiles::ADD_RS128_SECURITY_BITS,
                "security_scope": ProfileCode::AddRs128.security(),
                "certification": profiles::ADD_RS128_STATUS,
                "timing_status": if args.developer_smoke { "developer-only" } else { "campaign" },
            });
            record["schema"] = json!("gust-bf128-paired-verify-v1");
            writeln!(file, "{record}")?;
            (time, Some(hashes))
        } else {
            let mut times = vec![Duration::ZERO; args.reps.get()];
            let mut hashes = None;
            for t in &mut times {
                let start = Instant::now();
                let result = if binary128 {
                    pcs.verify_with_query_visits(
                        &commitment,
                        &point,
                        claim,
                        &decoded,
                        args.mode(),
                        &mut tree_visits,
                    )
                } else {
                    pcs.verify(&commitment, &point, claim, &decoded, args.mode())
                }
                .expect("completed Gust verification");
                *t = start.elapsed();
                if binary128 {
                    assert_eq!(tree_visits, expected_visits);
                }
                assert_eq!(result.transcript, transcript);
                assert_eq!(result.queries, queries);
                if let Some(n) = hashes {
                    assert_eq!(n, result.hashes);
                }
                hashes = Some(result.hashes);
            }
            (median_verify(&mut times), hashes)
        };
        // Hold the committed oracle through the end of the verified trial.
        std::hint::black_box(&data);
        emit(
            args,
            trial,
            Metrics {
                process_setup: (trial == 0 || binary128).then_some(setup),
                table_bytes: Some(table_bytes),
                commit,
                open,
                verify: verify_time,
                // Historical rows count the entire argument; BF128 splits the streams.
                proof_bytes: wire.len() + if binary128 { 0 } else { commitment_wire.len() },
                commitment_bytes: commitment_wire.len(),
                query_unit: "columns-summed-across-trees",
                tree_visits: if binary128 {
                    tree_visits
                } else {
                    expected_visits
                },
                distinct_tree_rows: decoded.opened_rows(),
                hashes,
                queries,
                pow_effective: 0,
                pow_schedule: "0".into(),
                parts: profile_open.then_some(parts),
                setup_id: hex(&pcs.setup_id()),
                native_chain_id: hex(&pcs.native_chain_id()),
                top_commitment: hex(&commitment.root),
                public_commitment: hex(&commitment_wire),
                proof_digest: wire_hash.finalize().to_hex().to_string(),
            },
        );
    }
    Ok(())
}

fn run_whir(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let cfg = whir::config(args.mu, args.pow)?;
    let info = whir::info(&cfg);
    let bench = WhirBench::new(cfg);
    let setup = start.elapsed();
    // Both prover and verifier are warmed by trial zero and then reused.
    for trial in 0..args.warmup + args.trials {
        let seed = &args.seed_bytes().unwrap();
        let mut tape = fixture(seed, b"message", trial as u64).finalize_xof();
        let msg: Vec<_> = (0..1 << args.mu)
            .map(|_| Goldilocks::sample(&mut tape))
            .collect();
        let sample = bench.trial(
            msg,
            &mut fixture(seed, b"point", trial as u64).finalize_xof(),
            args.reps,
        );
        emit(
            args,
            trial as u64,
            Metrics {
                process_setup: (trial == 0).then_some(setup),
                table_bytes: None,
                commit: sample.commit,
                open: sample.open,
                verify: sample.verify,
                proof_bytes: sample.proof_bytes,
                commitment_bytes: sample.commitment_bytes,
                query_unit: "native-queries-summed-across-rounds",
                tree_visits: info.round_queries.clone(),
                distinct_tree_rows: Vec::new(),
                hashes: Some(sample.verify_hashes),
                queries: info.queries,
                pow_effective: info.effective_pow,
                pow_schedule: info
                    .pow_schedule
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(":"),
                parts: None,
                setup_id: String::new(),
                native_chain_id: String::new(),
                top_commitment: String::new(),
                public_commitment: String::new(),
                proof_digest: String::new(),
            },
        );
    }
    Ok(())
}

fn fixed_rate_pair<F: Sample, E: Sample + ExtensionField<F>>(
    args: &Args,
    ids: impl Fn(usize, &[u8; 32], Rate) -> SetupIds,
    setup: impl Fn(usize, &[u8; 32], Rate) -> Pcs<F, E>,
) -> serde_json::Value {
    let seed = args.seed_bytes().unwrap_or([0; 32]);
    let inflated = ids(args.mu, &seed, Rate::Inflated);
    let fixed = ids(args.mu, &seed, Rate::Fixed);
    let a = Profile::inflated(args.field.label(), args.mu);
    let b = Profile::load(args.field.label(), args.mu, Rate::Fixed);
    let dimensions: Vec<_> = a.stages.iter().map(|s| (s.k, s.n, s.rows())).collect();
    assert!(
        dimensions
            .iter()
            .copied()
            .eq(b.stages.iter().map(|s| (s.k, s.n, s.rows())))
    );
    assert_eq!(inflated.native_chain, fixed.native_chain);
    assert_ne!(inflated.setup, fixed.setup);
    let mut record = json!({
        "seed": hex(&seed), "native_chain_id": hex(&fixed.native_chain),
        "inflated_setup_id": hex(&inflated.setup), "fixed_setup_id": hex(&fixed.setup),
        "native_stage_dimensions": dimensions,
        "commitment_binding_scope": "profile-specific",
    });
    if args.check_fixed_rate_commitment {
        let commit = |rate, expected: SetupIds| {
            // Both sides get the exact benchmark warmup input; allocate one
            // setup, message, and oracle at a time. No timers or openings.
            let mut tape = fixture(&seed, b"message", 0).finalize_xof();
            let msg = (0..1 << args.mu).map(|_| F::sample(&mut tape)).collect();
            let pcs = setup(args.mu, &seed, rate);
            assert_eq!(pcs.setup_id(), expected.setup);
            assert_eq!(pcs.native_chain_id(), expected.native_chain);
            pcs.commit(msg).0
        };
        let cm_a = commit(Rate::Inflated, inflated);
        let cm_b = commit(Rate::Fixed, fixed);
        assert_eq!(
            cm_a.root, cm_b.root,
            "fixed rate changed the native top root"
        );
        record["top_commitments"] =
            json!({"trial": 0, "inflated": hex(&cm_a.root), "fixed": hex(&cm_b.root)});
        record["public_commitments"] =
            json!({"trial": 0, "inflated": hex(&cm_a.to_bytes()), "fixed": hex(&cm_b.to_bytes())});
    }
    record
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if !matches!(args.mu, 20 | 22 | 24 | 26 | 28) || !(args.preflight || args.run) {
        return Err("select --preflight or --run and a frozen mu=20,22,24,26,28".into());
    }
    if args.check_fixed_rate_commitment
        && (!matches!(args.backend, Backend::Gust)
            || args.rate != RateArg::Fixed
            || args.mu != 24
            || cfg!(debug_assertions))
    {
        return Err("the untimed commitment probe requires a release build and --preflight --rate fixed --mu 24 --seed ...".into());
    }
    if args.fixture_receipts.is_some() && matches!(args.backend, Backend::P3Whir) {
        return Err("paired fixture receipts are for Gust, HyperFold and BaseFold".into());
    }
    let selected = args.profile_code();
    if args.paired_verify_json.is_some()
        && (!matches!(selected, Some(ProfileCode::AddRs128)) || args.threads < 2)
    {
        return Err(
            "--paired-verify-json requires the BF128 benchmark run with --threads >= 2".into(),
        );
    }
    if (matches!(args.backend, Backend::GustHfcRs)
        || matches!(args.field, Field::Binary64 | Field::Binary128))
        && selected.is_none()
    {
        return Err("Gust[HFC-RS] uses Goldilocks and Gust[Add-RS] uses binary64 or binary128; both support 24, 26, and 28 variables".into());
    }
    if args.binary128() {
        if args.variant != Strategy::Gust || args.verify_mode != Mode::Dedup {
            return Err("BF128 uses the standard Gust prover and deduplicating verifier".into());
        }
        if args.seed.is_some_and(|seed| !seed.lowercase) {
            return Err("BF128 case seed must be exactly 64 lowercase hex digits".into());
        }
        if args.run && (args.trials != 1 || args.warmup != 0) {
            return Err("BF128 needs --trials 1 --warmup 0".into());
        }
        if !args.developer_smoke && args.trial_index.unwrap_or(0) > 3 {
            return Err("BF128 benchmark trial index must be in 0..=3".into());
        }
        if args.run {
            // Reconcile the exact receipt before emitting a row labeled 100-bit.
            profile_preflight::preflight(&args, ProfileCode::AddRs128);
        }
    } else if args.developer_smoke || args.trial_index.is_some() || args.profile_open {
        return Err("--developer-smoke, --trial-index and --profile-open are BF128-only".into());
    }
    if args.check_fixed_rate_commitment && !args.legacy {
        return Err("the paired fixed-rate probe requires --legacy".into());
    }
    let mut hyperfold_config = None;
    match args.backend {
        Backend::Gust | Backend::GustHfcRs => {
            if args.pow != 0
                || (selected.is_none()
                    && args.rate == RateArg::Fixed
                    && !matches!(args.mu, 24 | 28))
            {
                return Err("Gust uses zero PoW; fixed-rate is only certified at mu=24,28".into());
            }
        }
        Backend::Basefold | Backend::GustBasefold => {
            if !matches!(args.mu, 24 | 26 | 28)
                || !matches!(args.field, Field::Goldilocks | Field::M127)
                || args.pow != 0
                || args.variant != Strategy::Gust
                || args.verify_mode != Mode::Dedup
                || (selected.is_none() && args.rate != RateArg::Inflated)
            {
                return Err("use the matched BaseFold profiles (Goldilocks/M127, mu=24,26,28, default strategy flags and no PoW)".into());
            }
        }
        Backend::P3Whir => {
            if !matches!(args.mu, 24 | 26 | 28)
                || !matches!(args.field, Field::Goldilocks)
                || !matches!(args.pow, 0 | 20)
                || args.variant != Strategy::Gust
                || args.verify_mode != Mode::Dedup
                || args.rate != RateArg::Inflated
            {
                return Err(
                    "use the planned native Goldilocks WHIR parameters (mu=24,26,28; pow=0,20)"
                        .into(),
                );
            }
        }
        Backend::Hyperfold => {
            hyperfold_config = Some(hyperfold::config(&args)?);
        }
    }
    if args.preflight && args.backend.is_basefold_pair() {
        let mut check = match args.field {
            Field::Goldilocks => basefold::preflight::<Goldilocks, GoldExt2>(&args),
            Field::M127 => basefold::preflight::<Mersenne127, Mersenne127>(&args),
            Field::P64 | Field::Binary64 | Field::Binary128 => unreachable!(),
        };
        check["source_sha"] = json!(SOURCE_SHA);
        check["release_build"] = json!(!cfg!(debug_assertions));
        println!("{check}");
        return Ok(());
    }
    if args.preflight {
        if let Some((cfg, receipt)) = &hyperfold_config {
            let mut output = hyperfold::preflight(
                *cfg,
                receipt.as_ref(),
                &args.seed_bytes().unwrap_or([0; 32]),
            );
            output["source_sha"] = json!(SOURCE_SHA);
            output["release_build"] = json!(!cfg!(debug_assertions));
            println!("{output}");
            return Ok(());
        }
        if let Some(code) = selected {
            let mut output = profile_preflight::preflight(&args, code);
            output["source_sha"] = json!(SOURCE_SHA);
            output["release_build"] = json!(!cfg!(debug_assertions));
            println!("{output}");
            return Ok(());
        }
        let mut output =
            json!({"status":"ready", "mu":args.mu,"security_bits":100,"pow_requested":args.pow});
        match matches!(args.backend, Backend::P3Whir).then(|| whir::config(args.mu, args.pow)) {
            Some(Ok(cfg)) => {
                let info = whir::info(&cfg);
                output["pow_effective"] = json!(info.effective_pow);
                output["pow_schedule"] = json!(info.pow_schedule);
                output["queries"] = json!(info.queries);
                output["tree_query_visits"] = json!(info.round_queries);
                output["query_unit"] = json!("native-queries-summed-across-rounds");
                output["security_scope"] = json!("official WHIR native parameter target");
            }
            Some(Err(err)) => {
                output["status"] = json!("unsupported");
                output["reason"] = json!(err.to_string());
            }
            None => {
                let p = Profile::load(args.field.label(), args.mu, args.rate());
                let receipt = johnson::receipt(&p, Ledger::select(p.field, p.rate));
                output["pow_effective"] = json!(0);
                output["queries"] = receipt["totals"]["queries"].clone();
                output["security_scope"] = json!("interactive-per-challenge");
                output["code"] = json!(args.field.code());
                output["gust_receipt"] = receipt;
                if args.rate == RateArg::Fixed {
                    output["fixed_rate_pair"] = match args.field {
                        Field::Goldilocks => fixed_rate_pair(
                            &args,
                            Pcs::<Goldilocks, GoldExt2>::setup_ids,
                            Pcs::<Goldilocks, GoldExt2>::setup_with_rate,
                        ),
                        Field::P64 => fixed_rate_pair(
                            &args,
                            Pcs::<Fp64, Fp64Quad>::setup_ids,
                            Pcs::<Fp64, Fp64Quad>::setup_with_rate,
                        ),
                        Field::M127 => fixed_rate_pair(
                            &args,
                            Pcs::<Mersenne127, Mersenne127>::setup_ids,
                            Pcs::<Mersenne127, Mersenne127>::setup_with_rate,
                        ),
                        Field::Binary64 | Field::Binary128 => unreachable!(),
                    };
                }
            }
        }
        output["source_sha"] = json!(SOURCE_SHA);
        output["release_build"] = json!(!cfg!(debug_assertions));
        println!("{output}");
        return Ok(());
    }
    if cfg!(debug_assertions) {
        return Err("timing requires a release build".into());
    }
    if args.threads == 0 || args.trials == 0 {
        return Err("--threads and --trials must be positive".into());
    }
    args.warmup
        .checked_add(args.trials)
        .ok_or("warmup and trial counts overflow")?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;
    if args.binary128() {
        println!("{HEADER},{BF128_COLUMNS}");
    } else {
        println!("{HEADER}");
    }
    match args.backend {
        Backend::Gust | Backend::GustHfcRs => match selected {
            Some(ProfileCode::GoldRs) => {
                run_gust(&args, Pcs::<Goldilocks, GoldExt2>::setup_profile_rs)
            }
            Some(ProfileCode::GoldHfcRs) => {
                run_gust(&args, Pcs::<Goldilocks, GoldExt2>::setup_profile_hfc_rs)
            }
            Some(ProfileCode::M127HfcQa) => {
                run_gust(&args, Pcs::<Mersenne127, Mersenne127>::setup_profile_hfc_qa)
            }
            Some(ProfileCode::AddRs) => run_gust(
                &args,
                Pcs::<BinaryField64, BinaryField128>::setup_profile_add_rs,
            ),
            Some(ProfileCode::AddRs128) => run_gust(&args, Binary128AddRs::setup_profile_add_rs128),
            Some(ProfileCode::M127BaseFold) => unreachable!(),
            None => match args.field {
                Field::Goldilocks => run_gust(&args, Pcs::<Goldilocks, GoldExt2>::setup_with_rate),
                Field::P64 => run_gust(&args, Pcs::<Fp64, Fp64Quad>::setup_with_rate),
                Field::M127 => run_gust(&args, Pcs::<Mersenne127, Mersenne127>::setup_with_rate),
                Field::Binary64 | Field::Binary128 => unreachable!(),
            },
        }?,
        Backend::P3Whir => run_whir(&args)?,
        Backend::Hyperfold => {
            let (cfg, receipt) = hyperfold_config.unwrap();
            hyperfold::run(&args, cfg, receipt.as_ref())?;
        }
        Backend::Basefold | Backend::GustBasefold => match args.field {
            Field::Goldilocks => basefold::run::<Goldilocks, GoldExt2>(&args)?,
            Field::M127 => basefold::run::<Mersenne127, Mersenne127>(&args)?,
            Field::P64 | Field::Binary64 | Field::Binary128 => unreachable!(),
        },
    }
    Ok(())
}
