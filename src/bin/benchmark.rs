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
    fields::{
        BinaryField64, BinaryField128, Fp64, Fp64Quad, GoldExt2, Goldilocks, Mersenne127, Sample,
    },
    gust::{Commitment, OpenTimings, Pcs, Proof, SetupIds, Variant, VerifyMode},
    params::{Ledger, Profile, Rate, TERMINAL_K},
    profiles::Code as ProfileCode,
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
    seed: Option<[u8; 32]>,
    #[arg(long, requires = "run", hide = true)]
    fixture_receipts: Option<PathBuf>,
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
        }
    }
    fn code(self) -> &'static str {
        match self {
            Self::Goldilocks => "rs",
            Self::Binary64 => "add-rs",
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
            (Backend::GustBasefold, Field::M127) => Some(ProfileCode::M127BaseFold),
            _ => None,
        }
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

fn seed(hex: &str) -> Result<[u8; 32], String> {
    if hex.len() != 64 || !hex.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("seed must be exactly 64 hex digits".into());
    }
    Ok(std::array::from_fn(|i| {
        u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()
    }))
}

fn fixture(seed: &[u8; 32], tag: &[u8], trial: usize) -> blake3::Hasher {
    let mut h = blake3::Hasher::new_keyed(seed);
    h.update(b"gust/campaign/fixture/v1");
    h.update(&(tag.len() as u64).to_le_bytes());
    h.update(tag);
    h.update(&(trial as u64).to_le_bytes());
    h
}

fn trial_fixture<F: P3Field, E: BasedVectorSpace<F>, M>(
    seed: &[u8; 32],
    mu: usize,
    trial: usize,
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

fn emit(args: &Args, trial: usize, m: Metrics) {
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
        usize::from(trial < args.warmup).to_string(),
        rayon::current_num_threads().to_string(),
        whir::SECURITY_BITS.to_string(),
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
    println!("{}", row.join(","));
    io::stdout().flush().unwrap();
}

fn run_gust<F: Sample, E: Sample + ExtensionField<F>>(
    args: &Args,
    setup: impl Fn(usize, &[u8; 32], Rate) -> Pcs<F, E>,
) -> io::Result<()> {
    let seed = args.seed.as_ref().unwrap();
    let receipts = args
        .fixture_receipts
        .as_ref()
        .map(File::create_new)
        .transpose()?;
    let start = Instant::now();
    let pcs = setup(args.mu, seed, args.rate());
    run_prepared_gust(args, pcs, start.elapsed(), receipts, E::sample)
}

fn run_prepared_gust<F, E, P>(
    args: &Args,
    pcs: Pcs<F, E>,
    setup: Duration,
    mut receipts: Option<File>,
    sample_point: impl Fn(&mut blake3::OutputReader) -> P,
) -> io::Result<()>
where
    F: Sample,
    E: Sample + ExtensionField<F>,
    P: BasedVectorSpace<F> + Into<E>,
{
    let seed = args.seed.as_ref().unwrap();
    let table_bytes = pcs.table_bytes();
    // Reuse the same PCS and its lazy DFT caches after the warmup.
    for trial in 0..args.warmup + args.trials {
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
        let (proof, transcript) =
            pcs.open_profiled(&data, &point, claim, args.variant(), &mut parts);
        let open = start.elapsed();
        let wire = proof.to_bytes();
        let commitment_wire = commitment.to_bytes();
        let decoded = Proof::from_bytes(&wire).unwrap();
        let commitment =
            Commitment::from_bytes(&commitment_wire, pcs.profile().commit_points).unwrap();
        assert_eq!(commitment_wire, commitment.to_bytes());
        assert_eq!(wire, decoded.to_bytes());
        assert_eq!(decoded.terminal_message().len(), TERMINAL_K);
        let mut wire_hash = blake3::Hasher::new();
        wire_hash.update(&commitment_wire);
        wire_hash.update(&wire);
        let mut times = vec![Duration::ZERO; args.reps.get()];
        let mut hashes = None;
        let queries = pcs.profile().stages.iter().map(|s| s.queries).sum();
        for t in &mut times {
            let start = Instant::now();
            let result = pcs
                .verify(&commitment, &point, claim, &decoded, args.mode())
                .expect("completed Gust verification");
            *t = start.elapsed();
            assert_eq!(result.transcript, transcript);
            assert_eq!(result.queries, queries);
            if let Some(n) = hashes {
                assert_eq!(n, result.hashes);
            }
            hashes = Some(result.hashes);
        }
        // Hold the committed oracle through the end of the verified trial.
        std::hint::black_box(&data);
        emit(
            args,
            trial,
            Metrics {
                process_setup: (trial == 0).then_some(setup),
                table_bytes: Some(table_bytes),
                commit,
                open,
                verify: median_verify(&mut times),
                proof_bytes: commitment_wire.len() + wire.len(),
                commitment_bytes: commitment_wire.len(),
                query_unit: "columns-summed-across-trees",
                tree_visits: pcs.profile().stages.iter().map(|s| s.queries).collect(),
                distinct_tree_rows: decoded.opened_rows(),
                hashes,
                queries,
                pow_effective: 0,
                pow_schedule: "0".into(),
                parts: Some(parts),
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
        let seed = args.seed.as_ref().unwrap();
        let mut tape = fixture(seed, b"message", trial).finalize_xof();
        let msg: Vec<_> = (0..1 << args.mu)
            .map(|_| Goldilocks::sample(&mut tape))
            .collect();
        let sample = bench.trial(
            msg,
            &mut fixture(seed, b"point", trial).finalize_xof(),
            args.reps,
        );
        emit(
            args,
            trial,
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
    let seed = args.seed.unwrap_or([0; 32]);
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
    if (matches!(args.backend, Backend::GustHfcRs) || matches!(args.field, Field::Binary64))
        && selected.is_none()
    {
        return Err("Gust[HFC-RS] uses Goldilocks and Gust[Add-RS] uses binary64; both support 24, 26, and 28 variables".into());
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
            Field::P64 | Field::Binary64 => unreachable!(),
        };
        check["source_sha"] = json!(SOURCE_SHA);
        check["release_build"] = json!(!cfg!(debug_assertions));
        println!("{check}");
        return Ok(());
    }
    if args.preflight {
        if let Some((cfg, receipt)) = &hyperfold_config {
            let mut output =
                hyperfold::preflight(*cfg, receipt.as_ref(), &args.seed.unwrap_or([0; 32]));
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
                        Field::Binary64 => unreachable!(),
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
    println!("{HEADER}");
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
            Some(ProfileCode::M127BaseFold) => unreachable!(),
            None => match args.field {
                Field::Goldilocks => run_gust(&args, Pcs::<Goldilocks, GoldExt2>::setup_with_rate),
                Field::P64 => run_gust(&args, Pcs::<Fp64, Fp64Quad>::setup_with_rate),
                Field::M127 => run_gust(&args, Pcs::<Mersenne127, Mersenne127>::setup_with_rate),
                Field::Binary64 => unreachable!(),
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
            Field::P64 | Field::Binary64 => unreachable!(),
        },
    }
    Ok(())
}
