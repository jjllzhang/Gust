//! Commit, Open, and Verify for the frozen Gust profiles.

use std::{
    collections::BTreeMap,
    marker::PhantomData,
    time::{Duration, Instant},
};

use p3_field::{Algebra, BasedVectorSpace, ExtensionField, Field};
use p3_matrix::dense::RowMajorMatrix;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    basefold::{BaseFoldField, SharedSetup},
    beep::{self, RankOne, Tail, eq_table},
    codes::Code,
    fields::{
        BinaryField64, BinaryField128, Fp64, Fp64Quad, GoldExt2, Goldilocks, Mersenne127, Sample,
    },
    inflate::SparseParity,
    merkle::{self, Digest, HashCounts, OpenRows, Tree, unique},
    params::{Profile, Rate, Stage, TERMINAL_K},
    profiles,
    transcript::{Transcript, VERSION},
};

const WIRE: &[u8] = b"gust/postcard/v2:commitment[root,ood-scalars-unframed];stages[beep-vector,root-next,ood,base-or-challenge-multiproof],g0;canonical-le-field-limbs,constant-first";
const BASEFOLD: &[u8] =
    b"basefold:v2.1:c=2;k0=128;g0=systematic-lagrange-integer-nodes;native-half-address;full-bitrev-message";
const RS: &[u8] = b"rs:v1:n=2k;natural-h;g=7^((p-1)/n)";
const P8QA: &[u8] =
    b"p8qa:v1:n=2k;k0=256;qa=systematic-wht-units;P8[s,b]=binom(s+b,b);D0=1;D1..7=F*;h+s*nchild;shared-prefix";

#[derive(Clone, Copy, Default)]
pub enum Variant {
    #[default]
    Gust,
    Reencode,
}

#[derive(Clone, Copy, Default)]
pub enum VerifyMode {
    #[default]
    Dedup,
    Naive,
}

#[derive(Serialize, Deserialize)]
#[serde(bound = "")]
pub struct Proof<F: Sample, E: Sample> {
    stages: Vec<StageProof<F, E>>,
    #[serde(with = "crate::wire::vector")]
    g0: Vec<E>,
}

impl<F: Sample, E: Sample> Proof<F, E> {
    pub fn opened_rows(&self) -> Vec<usize> {
        self.stages
            .iter()
            .map(|s| match &s.opening {
                Opening::Base(rows) => rows.rows.len(),
                Opening::Challenge(rows) => rows.rows.len(),
            })
            .collect()
    }

    pub fn terminal_message(&self) -> &[E] {
        &self.g0
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        postcard::to_allocvec(self).unwrap()
    }

    pub fn from_bytes(bytes: &[u8]) -> postcard::Result<Self> {
        let (proof, rest) = postcard::take_from_bytes(bytes)?;
        if !rest.is_empty() {
            return Err(postcard::Error::DeserializeBadEncoding);
        }
        Ok(proof)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(bound = "")]
struct StageProof<F: Sample, E: Sample> {
    beep: Vec<beep::Message<E>>,
    root_next: Option<Digest>,
    #[serde(with = "crate::wire::vector")]
    ood: Vec<E>,
    opening: Opening<F, E>,
}

#[derive(Serialize, Deserialize)]
#[serde(bound = "")]
enum Opening<F: Sample, E: Sample> {
    Base(OpenRows<F>),
    Challenge(OpenRows<E>),
}

/// A Merkle root and the full-message OOD evaluations fixed at Commit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Commitment<E: Sample> {
    pub root: Digest,
    pub ood: Vec<E>,
}

impl<E: Sample> Commitment<E> {
    /// The profile supplies the number of fixed-width scalars; no length prefix.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(32 + self.ood.len() * E::NUM_BYTES);
        bytes.extend_from_slice(&self.root);
        bytes.extend(self.ood.iter().flat_map(|&value| value.into_bytes()));
        bytes
    }

    pub fn from_bytes(bytes: &[u8], points: usize) -> postcard::Result<Self> {
        use postcard::Error::DeserializeBadEncoding;
        let len = points
            .checked_mul(E::NUM_BYTES)
            .and_then(|n| n.checked_add(32));
        if Some(bytes.len()) != len {
            return Err(DeserializeBadEncoding);
        }
        let (root, values) = bytes.split_at(32);
        let ood = values
            .chunks_exact(E::NUM_BYTES)
            .map(|bytes| E::from_commitment_bytes(bytes).ok_or(DeserializeBadEncoding))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            root: root.try_into().unwrap(),
            ood,
        })
    }
}

pub struct ProverData<F: Sample, E: Sample> {
    setup_id: Digest,
    commitment: Commitment<E>,
    message: Vec<F>,
    tree: Tree<F>,
}

pub struct Verification<E> {
    pub transcript: Digest,
    pub terminal_weights: Vec<E>,
    pub hashes: usize,
    /// Query draws, including with-replacement repetitions.
    pub queries: usize,
}

#[derive(Default)]
pub struct OpenTimings {
    pub beep: Duration,
    /// Full native-column folding only; Reencode never enters this interval.
    pub fold: Duration,
    pub decompose: Duration,
    pub parity: Duration,
    pub merkle: Duration,
    pub ood: Duration,
    pub weights: Duration,
    pub open_rows: Duration,
}

fn measure<T>(
    timings: &mut Option<&mut OpenTimings>,
    field: fn(&mut OpenTimings) -> &mut Duration,
    run: impl FnOnce() -> T,
) -> T {
    if let Some(timings) = timings.as_deref_mut() {
        let start = Instant::now();
        let value = run();
        *field(timings) += start.elapsed();
        value
    } else {
        run()
    }
}

#[derive(Clone, Copy)]
pub struct SetupIds {
    pub setup: Digest,
    pub native_chain: Digest,
}

/// `F` supplies input symbols and parity coefficients, `E` challenges, and `C` native code coefficients.
pub struct Pcs<F, E, C = F> {
    profile: Profile,
    ids: SetupIds,
    codes: Vec<Code<C>>,
    encode_commit: fn(&Code<C>, &[F], usize) -> RowMajorMatrix<F>,
    parity: Vec<SparseParity<F>>,
    fill_parity: fn(&SparseParity<F>, &mut RowMajorMatrix<E>),
    challenge: PhantomData<E>,
}

macro_rules! field_setup {
    ($base:ty, $challenge:ty, $name:literal, $code:expr, $build:expr) => {
        impl Pcs<$base, $challenge> {
            pub fn setup(mu: usize, public_seed: &[u8; 32]) -> Self {
                Self::setup_with_rate(mu, public_seed, Rate::Inflated)
            }

            pub fn setup_with_rate(mu: usize, public_seed: &[u8; 32], rate: Rate) -> Self {
                Self::set_up(Profile::load($name, mu, rate), public_seed, $code, $build)
            }

            /// Compute the same IDs as Setup without materializing any code tables.
            pub fn setup_ids(mu: usize, public_seed: &[u8; 32], rate: Rate) -> SetupIds {
                Self::derive_ids(&Profile::load($name, mu, rate), public_seed, $code)
            }
        }
    };
}

field_setup!(Goldilocks, GoldExt2, "goldilocks", RS, |p, _| Code::rs(
    p.stages[0].k
));
field_setup!(Fp64, Fp64Quad, "p64", P8QA, |p, key| Code::p8qa(
    p.stages[0].k,
    TERMINAL_K,
    key
));
field_setup!(Mersenne127, Mersenne127, "M127", P8QA, |p, key| Code::p8qa(
    p.stages[0].k,
    TERMINAL_K,
    key
));

impl Pcs<Goldilocks, GoldExt2> {
    pub fn setup_profile_rs(mu: usize, seed: &[u8; 32], rate: Rate) -> Self {
        let profile = profiles::Code::GoldRs.profile(mu, rate);
        let ids = Self::profile_ids(profiles::Code::GoldRs, mu, seed, rate);
        let code = Code::rs(profile.stages[0].k);
        Self::from_code(profile, seed, ids, code)
    }

    pub fn setup_profile_hfc_rs(mu: usize, seed: &[u8; 32], rate: Rate) -> Self {
        let family = profiles::Code::GoldHfcRs;
        let code = Code::hfc_rs(family.native_hfc_geometry(mu).unwrap(), seed);
        Self::from_code(
            family.profile(mu, rate),
            seed,
            Self::profile_ids(family, mu, seed, rate),
            code,
        )
    }
}

impl Pcs<Mersenne127, Mersenne127> {
    pub fn setup_profile_hfc_qa(mu: usize, seed: &[u8; 32], rate: Rate) -> Self {
        let family = profiles::Code::M127HfcQa;
        let code = Code::hfc_qa(family.native_hfc_geometry(mu).unwrap(), seed);
        Self::from_code(
            family.profile(mu, rate),
            seed,
            Self::profile_ids(family, mu, seed, rate),
            code,
        )
    }
}

const ADD_RS: &[u8] = b"add-rs:v1:n=2k;p3-tower-64;cantor-natural;lch;s_j=(x^2+x)^compose-j";

impl Pcs<BinaryField64, BinaryField128> {
    pub fn setup_profile_add_rs(mu: usize, seed: &[u8; 32], rate: Rate) -> Self {
        Self::setup_add_rs(profiles::Code::AddRs.profile(mu, rate), seed)
    }

    /// Set up an explicit Add-RS profile. Geometry is not a soundness certificate.
    pub fn setup_add_rs(profile: Profile, seed: &[u8; 32]) -> Self {
        assert_eq!(profile.field, "binary64");
        assert_eq!(profile.stages.last().unwrap().k, TERMINAL_K);
        assert_eq!(profile.commit_points, 1);
        let ids = Self::profile_code_ids(&profile, seed, profiles::Code::AddRs);
        let code = Code::add_rs(profile.stages[0].k);
        Self::from_code(profile, seed, ids, code)
    }
}

/// BF128 symbols, challenges, and parity coefficients. Cantor twiddles still
/// lie in the nested BF64 subfield and act on full-width BF128 symbols.
pub type Binary128AddRs = Pcs<BinaryField128, BinaryField128, BinaryField64>;

impl Binary128AddRs {
    pub fn setup_profile_add_rs128(mu: usize, seed: &[u8; 32], rate: Rate) -> Self {
        Self::setup_add_rs128(profiles::Code::AddRs128.profile(mu, rate), seed)
    }

    fn setup_add_rs128(profile: Profile, seed: &[u8; 32]) -> Self {
        assert_eq!(profile.field, "binary128");
        assert_eq!(profile.stages.last().unwrap().k, TERMINAL_K);
        assert_eq!(profile.commit_points, 1);
        let ids = Self::profile_code_ids(&profile, seed, profiles::Code::AddRs128);
        let code = Code::add_rs(profile.stages[0].k);
        let mut pcs = Self::from_code(profile, seed, ids, code);
        pcs.encode_commit = Code::encode_add_rs_commit;
        pcs.fill_parity = SparseParity::fill_bf128;
        pcs
    }
}

impl<F: BaseFoldField, E: Sample + ExtensionField<F>> Pcs<F, E> {
    pub fn setup_basefold(shared: &SharedSetup<F>) -> Self {
        Self::setup_basefold_profile(shared, Profile::basefold(F::PROFILE_FIELD, shared.mu()))
    }

    pub fn basefold_setup_ids(shared: &SharedSetup<F>) -> SetupIds {
        Self::derive_basefold_ids(shared, &Profile::basefold(F::PROFILE_FIELD, shared.mu()))
    }

    pub fn derive_basefold_ids(shared: &SharedSetup<F>, profile: &Profile) -> SetupIds {
        let native_chain = shared.chain_id();
        let profile_id = Self::parameter_id(profile, shared.seed(), BASEFOLD, shared.k0(), None);
        let mut id = Transcript::domain("Gust Johnson BaseFold comparison setup v3");
        id.bytes(b"profile-id", &profile_id);
        id.bytes(b"shared-native-chain-id", &native_chain);
        SetupIds {
            setup: id.digest(),
            native_chain,
        }
    }

    pub fn setup_basefold_profile(shared: &SharedSetup<F>, profile: Profile) -> Self {
        assert_eq!((profile.field, profile.mu), (F::PROFILE_FIELD, shared.mu()));
        assert!(profile.stages.last().unwrap().k >= shared.k0());
        let ids = Self::derive_basefold_ids(shared, &profile);
        let code = shared.gust_code(profile.stages[0].bits());
        Self::from_code(profile, shared.seed(), ids, code)
    }
}

impl<F, E, C> Pcs<F, E, C>
where
    C: Sample,
    F: Sample + ExtensionField<C>,
    E: Sample + ExtensionField<F> + ExtensionField<C>,
{
    /// IDs for the selected schedule, without materializing encoder tables.
    pub fn profile_ids(family: profiles::Code, mu: usize, seed: &[u8; 32], rate: Rate) -> SetupIds {
        Self::profile_code_ids(&family.profile(mu, rate), seed, family)
    }

    fn profile_code_ids(profile: &Profile, seed: &[u8; 32], family: profiles::Code) -> SetupIds {
        use profiles::Code::*;
        let description = match family {
            GoldRs => RS,
            AddRs | AddRs128 => ADD_RS,
            GoldHfcRs => b"hfc-rs:raw-interleaved-column;pascal8;native-seeds;coeff-subgroup-rs",
            M127HfcQa => b"hfc-qa:raw-interleaved-column;pascal8;native-seeds;systematic-qa",
            M127BaseFold => panic!("use derive_basefold_ids for a shared BaseFold setup"),
        };
        // Keep the original domain labels to preserve setup IDs and transcript bytes.
        let native_chain = family.native_hfc_geometry(profile.mu).map_or_else(
            || {
                Self::table_seed(
                    seed,
                    &blake3::hash(description).into(),
                    b"section7-native-chain",
                    profile.mu,
                )
            },
            |cfg| cfg.chain_id(seed, true),
        );
        let profile_id = Self::parameter_id(profile, seed, description, TERMINAL_K, None);
        let mut h = Transcript::domain("Gust section7-v1 setup");
        h.bytes(b"profile-id", &profile_id);
        h.bytes(b"native-chain-id", &native_chain);
        h.bytes(b"security-scope", family.security().as_bytes());
        SetupIds {
            setup: h.digest(),
            native_chain,
        }
    }

    fn parameter_id(
        profile: &Profile,
        public_seed: &[u8; 32],
        code_description: &[u8],
        seed_dimension: usize,
        paired_native_id: Option<Digest>,
    ) -> Digest {
        let mut pp = Transcript::domain("Gust public parameters v2");
        pp.bytes(b"version", VERSION);
        pp.bytes(b"proof-wire", WIRE);
        if F::FIXED_BINARY_WIRE || E::FIXED_BINARY_WIRE {
            pp.bytes(
                b"binary-proof-wire",
                b"canonical fixed-width binary tower le",
            );
        }
        pp.bytes(b"base-field", F::DOMAIN);
        pp.bytes(b"base-modulus-le", &F::order().to_bytes_le());
        pp.bytes(b"challenge-field-and-polynomial", E::DOMAIN);
        let degree = <E as BasedVectorSpace<F>>::DIMENSION;
        pp.number(b"challenge-degree", degree);
        pp.bytes(b"code-and-coordinate-order", code_description);
        pp.number(b"seed-dimension", seed_dimension);
        pp.number(b"rbr-target-bits", 100);
        pp.bytes(
            b"layout",
            b"boolean evaluations;rows*v+u;u is low log2(rows) bits",
        );
        pp.number(b"commit-ood-count", profile.commit_points);
        pp.bytes(
            b"merkle",
            b"gust/merkle/v1;blake3-256;binary;bare-root;pruned-sorted-unique-queries",
        );
        pp.bytes(
            b"setup-derivation",
            b"gust/setup/v1;keyed-table-subkeys-v1;distinct-support-full-field-parity",
        );
        pp.bytes(b"public-seed", public_seed);
        pp.number(b"mu", profile.mu);
        pp.number(b"stage-count", profile.stages.len());
        pp.number(b"terminal-stage", profile.stages.len() - 1);
        // Bind every column of every selected row, including d, T, L, and PoW.
        pp.bytes(b"profile-schema", profile.header.as_bytes());
        for (&row, stage) in profile.rows.iter().zip(&profile.stages) {
            assert_eq!(stage.degree, degree);
            pp.number(b"fold-bits", stage.bits());
            pp.bytes(b"profile-row", row.as_bytes());
        }
        if let Some(id) = paired_native_id {
            pp.bytes(b"fixed-rate-native-reference-id", &id);
        }
        pp.digest()
    }

    fn table_seed(public_seed: &[u8; 32], id: &Digest, tag: &[u8], index: usize) -> Digest {
        let mut h = blake3::Hasher::new_keyed(public_seed);
        h.update(b"gust/setup/table-subkey/v1");
        h.update(id);
        h.update(&(tag.len() as u64).to_le_bytes());
        h.update(tag);
        h.update(&(index as u64).to_le_bytes());
        *h.finalize().as_bytes()
    }

    fn seed_dimension(code_description: &[u8]) -> usize {
        if code_description == P8QA {
            TERMINAL_K
        } else {
            0
        }
    }

    fn derive_ids(profile: &Profile, public_seed: &[u8; 32], code_description: &[u8]) -> SetupIds {
        // The fixed-rate profile uses exactly the native chain of the same-seed inflated profile,
        // without materializing the inflated setup or its parity tables.
        let paired_native_id = (profile.rate == Rate::Fixed).then(|| {
            let inflated = Profile::inflated(profile.field, profile.mu);
            Self::parameter_id(
                &inflated,
                public_seed,
                code_description,
                Self::seed_dimension(code_description),
                None,
            )
        });
        let setup = Self::parameter_id(
            profile,
            public_seed,
            code_description,
            Self::seed_dimension(code_description),
            paired_native_id,
        );
        let native_chain = Self::table_seed(
            public_seed,
            &paired_native_id.unwrap_or(setup),
            b"native-chain",
            0,
        );
        SetupIds {
            setup,
            native_chain,
        }
    }

    fn set_up(
        profile: Profile,
        public_seed: &[u8; 32],
        code_description: &[u8],
        build_code: impl FnOnce(&Profile, &Digest) -> Code<C>,
    ) -> Self {
        let ids = Self::derive_ids(&profile, public_seed, code_description);
        let code = build_code(&profile, &ids.native_chain);
        Self::from_code(profile, public_seed, ids, code)
    }

    fn from_code(profile: Profile, public_seed: &[u8; 32], ids: SetupIds, code: Code<C>) -> Self {
        let parity_seed = |index| Self::table_seed(public_seed, &ids.setup, b"stage-parity", index);
        let mut codes = vec![code];
        let parity = profile
            .stages
            .iter()
            .enumerate()
            .map(|(j, s)| {
                if j != 0 {
                    codes.push(codes[j - 1].child(s.bits()));
                }
                assert_eq!((codes[j].dimension(), codes[j].length()), (s.k, s.n));
                SparseParity::new(s.n, s.height, s.w, j, &parity_seed(j))
            })
            .collect();
        Self {
            profile,
            ids,
            codes,
            encode_commit: Code::encode_rows_borrowed,
            parity,
            fill_parity: SparseParity::fill_parity,
            challenge: PhantomData,
        }
    }

    pub fn setup_id(&self) -> Digest {
        self.ids.setup
    }

    pub fn native_chain_id(&self) -> Digest {
        self.ids.native_chain
    }

    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    /// Materialized constant code and parity tables, not allocator or FFT-cache overhead.
    pub fn table_bytes(&self) -> usize {
        self.codes[0].table_bytes()
            + self
                .parity
                .iter()
                .map(SparseParity::table_bytes)
                .sum::<usize>()
    }

    /// Evaluate the Boolean table's multilinear extension in low-bit order.
    pub fn evaluate(&self, message: &[F], point: &[E]) -> E {
        assert_eq!(point.len(), self.profile.mu);
        assert_eq!(message.len(), 1 << point.len());
        evaluate_many(&message, &[point])[0]
    }

    pub fn commit(&self, message: Vec<F>) -> (Commitment<E>, ProverData<F, E>) {
        let top = (self.encode_commit)(&self.codes[0], &message, self.profile.stages[0].rows());
        let (root, tree) = merkle::commit(top);
        let (_, points) = self.commit_prefix(root);
        let points: Vec<_> = points.iter().map(Vec::as_slice).collect();
        let commitment = Commitment {
            root,
            ood: evaluate_many(&message, &points),
        };
        (
            commitment.clone(),
            ProverData {
                setup_id: self.setup_id(),
                commitment,
                message,
                tree,
            },
        )
    }

    fn commit_prefix(&self, root: Digest) -> (Transcript, Vec<Vec<E>>) {
        let mut t = Transcript::new();
        t.bytes(b"version", VERSION);
        t.bytes(b"setup-id", &self.setup_id());
        t.number(b"instance-mu", self.profile.mu);
        t.bytes(b"commitment-root", &root);
        let points = t.points(
            b"commit-ood-point",
            self.profile.commit_points,
            self.profile.mu,
        );
        (t, points)
    }

    fn opening_prefix(
        &self,
        cm: &Commitment<E>,
        point: &[E],
        value: E,
    ) -> (Transcript, Vec<EqTerm<E>>, E) {
        let (mut t, points) = self.commit_prefix(cm.root);
        t.scalars(b"commit-ood-values", &cm.ood);
        t.scalars(b"evaluation-point", point);
        t.scalars(b"evaluation-value", &[value]);
        let mut terms = vec![EqTerm::new(E::ONE, point.to_vec())];
        let mut claim = value;
        if !points.is_empty() {
            let gamma = t.vector::<E>(b"commit-ood-batch", points.len());
            claim += dot(&gamma, &cm.ood);
            terms.extend(
                points
                    .into_iter()
                    .zip(gamma)
                    .map(|(z, c)| EqTerm::new(c, z)),
            );
        }
        (t, terms, claim)
    }

    pub fn open(
        &self,
        data: &ProverData<F, E>,
        point: &[E],
        value: E,
        variant: Variant,
    ) -> (Proof<F, E>, Digest) {
        self.open_inner(data, point, value, variant, None)
    }

    pub fn open_profiled(
        &self,
        data: &ProverData<F, E>,
        point: &[E],
        value: E,
        variant: Variant,
        timings: &mut OpenTimings,
    ) -> (Proof<F, E>, Digest) {
        self.open_inner(data, point, value, variant, Some(timings))
    }

    fn open_inner(
        &self,
        data: &ProverData<F, E>,
        point: &[E],
        value: E,
        variant: Variant,
        mut timings: Option<&mut OpenTimings>,
    ) -> (Proof<F, E>, Digest) {
        assert_eq!(data.setup_id, self.setup_id());
        assert_eq!(point.len(), self.profile.mu);
        let (mut t, terms, mut claim) = self.opening_prefix(&data.commitment, point, value);
        let mut g = Vec::new();
        let mut rank: Vec<_> = measure(
            &mut timings,
            |p| &mut p.weights,
            || {
                terms
                    .into_iter()
                    .map(|term| {
                        RankOne::equality(
                            &data.message,
                            &term.point,
                            self.profile.stages[0].rows(),
                            term.coeff,
                        )
                    })
                    .collect()
            },
        );
        let mut stages = Vec::with_capacity(self.codes.len());
        let mut current = None;
        for (j, s) in self.profile.stages.iter().enumerate() {
            t.number(b"stage", j);
            let mut alpha = Vec::with_capacity(s.bits());
            let beep = measure(
                &mut timings,
                |p| &mut p.beep,
                || {
                    s.beep_points
                        .iter()
                        .enumerate()
                        .map(|(r, &count)| {
                            t.number(b"beep-microstep", r);
                            let step = if j == 0 && r == 0 {
                                beep::prover_step(&mut t, &data.message, &mut rank, count, claim)
                            } else {
                                beep::prover_step::<E, E>(&mut t, &g, &mut rank, count, claim)
                            };
                            g = step.folded;
                            alpha.push(step.alpha);
                            claim = step.claim;
                            step.message
                        })
                        .collect()
                },
            );
            let oracle = current
                .as_ref()
                .map_or(Oracle::Base(&data.tree), Oracle::Challenge);
            if j + 1 == self.codes.len() {
                t.scalars(b"terminal-message", &g);
                debug_assert_eq!(rank.iter().map(RankOne::value).sum::<E>(), claim);
                let addresses = terminal_addresses(&mut t, s);
                stages.push(StageProof {
                    beep,
                    root_next: None,
                    ood: Vec::new(),
                    opening: measure(
                        &mut timings,
                        |p| &mut p.open_rows,
                        || oracle.open(&unique(&addresses)),
                    ),
                });
                break;
            }

            let row_weights = measure(
                &mut timings,
                |p| &mut p.weights,
                || eq_table::<_, false>(&alpha),
            );
            let next_stage = &self.profile.stages[j + 1];
            let (mut matrix, native) = match variant {
                Variant::Gust => {
                    let word = measure(
                        &mut timings,
                        |p| &mut p.fold,
                        || oracle.fold_native(s.n, &row_weights),
                    );
                    let matrix = measure(
                        &mut timings,
                        |p| &mut p.decompose,
                        || self.codes[j].decompose(&word, next_stage.bits()),
                    );
                    (matrix, Some(word))
                }
                Variant::Reencode => {
                    let matrix = measure(
                        &mut timings,
                        |p| &mut p.decompose,
                        || self.codes[j + 1].encode_rows_borrowed(&g, next_stage.rows()),
                    );
                    (matrix, None)
                }
            };
            measure(
                &mut timings,
                |p| &mut p.parity,
                || (self.fill_parity)(&self.parity[j + 1], &mut matrix),
            );
            let (root_next, next) =
                measure(&mut timings, |p| &mut p.merkle, || merkle::commit(matrix));
            let (ood, mut ood_terms) = measure(
                &mut timings,
                |p| &mut p.ood,
                || {
                    let terms: Vec<_> = shift_points::<E>(&mut t, s, root_next)
                        .iter()
                        .map(|z| RankOne::equality::<E>(&g, z, next_stage.rows(), E::ONE))
                        .collect();
                    let values = terms.iter().map(RankOne::value).collect::<Vec<_>>();
                    (values, terms)
                },
            );
            let (addresses, beta) = shift_batch(&mut t, s, &ood);
            let (opening, columns) = measure(
                &mut timings,
                |p| &mut p.open_rows,
                || {
                    let indices = unique(&addresses);
                    let opening = oracle.open(&indices);
                    let columns = opening
                        .folded(&indices, &addresses, &row_weights, native.as_deref())
                        .unwrap();
                    (opening, columns)
                },
            );
            claim = combine(claim, &ood, &columns, &beta);

            rank = measure(
                &mut timings,
                |p| &mut p.weights,
                || {
                    let mut carry = Vec::new();
                    let mut native = BTreeMap::<usize, E>::new();
                    for term in rank {
                        debug_assert_eq!(term.a.len(), 1);
                        let coeff = beta[0] * term.a[0];
                        match term.tail {
                            Tail::Equality(point) => carry.push(RankOne::equality::<E>(
                                &g,
                                &point,
                                next_stage.rows(),
                                coeff,
                            )),
                            Tail::Native(x) => *native.entry(x).or_default() += coeff,
                        }
                    }
                    for (term, &b) in ood_terms.iter_mut().zip(&beta[1..]) {
                        term.scale(b);
                    }
                    carry.append(&mut ood_terms);
                    for (&x, &b) in addresses.iter().zip(&beta[1 + ood.len()..]) {
                        for (r, p) in self.parity[j].column_terms(x) {
                            *native.entry(r).or_default() += b * p;
                        }
                    }
                    let mut lanes = BTreeMap::<usize, Vec<E>>::new();
                    for (address, coeff) in native {
                        if !coeff.is_zero() {
                            let (h, low) = self.codes[j].split_column(address, next_stage.bits());
                            let a = lanes
                                .entry(h)
                                .or_insert_with(|| vec![E::ZERO; next_stage.rows()]);
                            for (slot, x) in a.iter_mut().zip(low) {
                                *slot += coeff * x;
                            }
                        }
                    }
                    // The native prefix of the new tree is M G_child, including
                    // the generator evaluations at h needed for sumcheck.
                    let width = next_stage.rows();
                    let committed = &merkle::matrix(&next).values;
                    carry.extend(lanes.into_iter().map(|(h, a)| RankOne {
                        a,
                        y: committed[h * width..][..width].to_vec(),
                        tail: Tail::Native(h),
                    }));
                    carry
                },
            );
            stages.push(StageProof {
                beep,
                root_next: Some(root_next),
                ood,
                opening,
            });
            current = Some(next);
        }
        (Proof { stages, g0: g }, t.digest())
    }

    /// Verify with serial Fiat–Shamir sequencing and parallel independent checks.
    /// Unauthenticated leaf values are used only in the algebraic checks;
    /// no result is returned until all Merkle paths verify.
    pub fn verify(
        &self,
        cm: &Commitment<E>,
        point: &[E],
        value: E,
        proof: &Proof<F, E>,
        mode: VerifyMode,
    ) -> Option<Verification<E>> {
        self.verify_inner::<false>(cm, point, value, proof, mode, &mut [])
    }

    /// Verify and record actual (with-replacement) query draws in stage order.
    pub fn verify_with_query_visits(
        &self,
        cm: &Commitment<E>,
        point: &[E],
        value: E,
        proof: &Proof<F, E>,
        mode: VerifyMode,
        visits: &mut [usize],
    ) -> Option<Verification<E>> {
        assert_eq!(visits.len(), self.profile.stages.len());
        self.verify_inner::<true>(cm, point, value, proof, mode, visits)
    }

    fn verify_inner<const RECORD_VISITS: bool>(
        &self,
        cm: &Commitment<E>,
        point: &[E],
        value: E,
        proof: &Proof<F, E>,
        mode: VerifyMode,
        visits: &mut [usize],
    ) -> Option<Verification<E>> {
        let last = self.codes.len() - 1;
        if proof.stages.len() != last + 1
            || point.len() != self.profile.mu
            || cm.ood.len() != self.profile.commit_points
            || proof.g0.len() != self.profile.stages[last].k
        {
            return None;
        }
        let (mut t, mut eq_terms, mut claim) = self.opening_prefix(cm, point, value);
        let mut native_terms: Vec<(usize, E)> = Vec::new();
        let mut root = cm.root;
        let mut authentication = Vec::with_capacity(last + 1);
        let mut terminal_weights = Vec::new();
        let mut queries = 0;
        for (j, (s, msg)) in self.profile.stages.iter().zip(&proof.stages).enumerate() {
            let base_opening = matches!(msg.opening, Opening::Base(_));
            if base_opening != (j == 0)
                || msg.ood.len() != s.shift_points
                || msg.beep.len() != s.bits()
            {
                return None;
            }
            t.number(b"stage", j);
            let mut alpha = Vec::with_capacity(s.bits());
            let mut scale = E::ONE;
            for r in 0..s.bits() {
                t.number(b"beep-microstep", r);
                let log_k = s.k.ilog2() as usize + s.bits() - 1 - r;
                let round =
                    beep::verifier_step(&mut t, &msg.beep[r], log_k, s.beep_points[r], claim)?;
                alpha.push(round.alpha);
                claim = round.claim;
                for term in &mut eq_terms {
                    term.fold(round.alpha, round.beta[0]);
                }
                scale *= round.beta[0];
                eq_terms.extend(
                    round
                        .points
                        .into_iter()
                        .zip(&round.beta[1..])
                        .map(|(point, &b)| EqTerm::new(b, point)),
                );
            }
            let row_weights = eq_table::<_, false>(&alpha);
            // The current group's low-bit folds carry prior terms from C_{j-1} to C_j.
            if j != 0 {
                for (x, coeff) in &mut native_terms {
                    let (address, factor) =
                        self.codes[j - 1].contract_column(*x, &alpha, &row_weights);
                    *x = address;
                    *coeff *= scale * factor;
                }
            }
            let addresses = if j == last {
                if msg.root_next.is_some() {
                    return None;
                }
                t.scalars(b"terminal-message", &proof.g0);
                terminal_weights = terminal_weight(&self.codes[j], &eq_terms, &native_terms, mode);
                if dot(&proof.g0, &terminal_weights) != claim {
                    return None;
                }
                terminal_addresses(&mut t, s)
            } else {
                let next = msg.root_next?;
                let points = shift_points(&mut t, s, next);
                let (addresses, beta) = shift_batch(&mut t, s, &msg.ood);
                queries += addresses.len();
                if RECORD_VISITS {
                    visits[j] = addresses.len();
                }
                let indices = unique(&addresses);
                let columns = msg
                    .opening
                    .folded_parallel(&indices, &addresses, &row_weights)?;
                claim = combine(claim, &msg.ood, &columns, &beta);
                for term in &mut eq_terms {
                    term.coeff *= beta[0];
                }
                eq_terms.extend(
                    points
                        .into_iter()
                        .zip(&beta[1..])
                        .map(|(p, &b)| EqTerm::new(b, p)),
                );
                for (_, coeff) in &mut native_terms {
                    *coeff *= beta[0];
                }
                for (&x, &b) in addresses.iter().zip(&beta[1 + s.shift_points..]) {
                    native_terms.extend(self.parity[j].column_terms(x).map(|(r, p)| (r, b * p)));
                }
                authentication.push((root, s.height, s.rows(), indices, &msg.opening));
                root = next;
                continue;
            };
            queries += addresses.len();
            if RECORD_VISITS {
                visits[j] = addresses.len();
            }
            let indices = unique(&addresses);
            let observed = msg
                .opening
                .folded_parallel(&indices, &addresses, &row_weights)?;
            let terminal_word = self.codes[j].encode_terminal(&proof.g0);
            if !addresses.iter().zip(observed).all(|(&x, got)| {
                let want = self.parity[j]
                    .column_terms(x)
                    .map(|(r, p)| terminal_word[r] * p)
                    .sum::<E>();
                got == want
            }) {
                return None;
            }
            authentication.push((root, s.height, s.rows(), indices, &msg.opening));
        }
        // The pruned MMCS verifies one tree serially. Counting locally keeps
        // otherwise independent trees from contending on a shared atomic.
        let check =
            |(root, height, width, indices, opening): (_, _, _, Vec<usize>, &Opening<F, E>)| {
                let counts = HashCounts::enabled();
                let valid = match opening {
                    Opening::Base(a) => a.verify(&counts, root, height, width, &indices),
                    Opening::Challenge(a) => a.verify(&counts, root, height, width, &indices),
                };
                valid.then(|| counts.total())
            };
        let hashes = if rayon::current_num_threads() == 1 {
            authentication
                .into_iter()
                .map(check)
                .sum::<Option<usize>>()?
        } else {
            authentication
                .into_par_iter()
                .map(check)
                .try_reduce(|| 0, |a, b| Some(a + b))?
        };
        Some(Verification {
            transcript: t.digest(),
            terminal_weights,
            hashes,
            queries,
        })
    }
}

enum Oracle<'a, F: Sample, E: Sample> {
    Base(&'a Tree<F>),
    Challenge(&'a Tree<E>),
}

impl<F: Sample, E: Sample + Algebra<F>> Oracle<'_, F, E> {
    fn fold_native(&self, n: usize, weights: &[E]) -> Vec<E> {
        fn fold<T: Sample, E: Sample + Algebra<T>>(
            tree: &Tree<T>,
            n: usize,
            weights: &[E],
        ) -> Vec<E> {
            let matrix = merkle::matrix(tree);
            let width = matrix.width;
            assert_eq!(width, weights.len());
            matrix.values[..n * width]
                .par_chunks_exact(width)
                .map(|row| dot(weights, row))
                .collect()
        }
        match self {
            Self::Base(tree) => fold(tree, n, weights),
            Self::Challenge(tree) => fold(tree, n, weights),
        }
    }

    fn open(&self, indices: &[usize]) -> Opening<F, E> {
        match self {
            Self::Base(tree) => Opening::Base(OpenRows::open(tree, indices)),
            Self::Challenge(tree) => Opening::Challenge(OpenRows::open(tree, indices)),
        }
    }
}

impl<F: Sample, E: Sample + Algebra<F>> Opening<F, E> {
    fn folded(
        &self,
        indices: &[usize],
        addresses: &[usize],
        weights: &[E],
        native: Option<&[E]>,
    ) -> Option<Vec<E>> {
        self.folded_impl::<false>(indices, addresses, weights, native)
    }

    fn folded_parallel(
        &self,
        indices: &[usize],
        addresses: &[usize],
        weights: &[E],
    ) -> Option<Vec<E>> {
        self.folded_impl::<true>(indices, addresses, weights, None)
    }

    fn folded_impl<const PARALLEL: bool>(
        &self,
        indices: &[usize],
        addresses: &[usize],
        weights: &[E],
        native: Option<&[E]>,
    ) -> Option<Vec<E>> {
        fn fold<T: Sample, E: Sample + Algebra<T>, const PARALLEL: bool>(
            rows: &OpenRows<T>,
            indices: &[usize],
            weights: &[E],
            native: Option<&[E]>,
        ) -> Option<Vec<E>> {
            if !rows.has_shape(indices.len(), weights.len()) {
                return None;
            }
            let row_value = |(&x, row): (&usize, &Vec<T>)| {
                native
                    .and_then(|n| n.get(x))
                    .copied()
                    .unwrap_or_else(|| dot(weights, row))
            };
            Some(
                if PARALLEL
                    && indices.len() * weights.len() >= 8192
                    && rayon::current_num_threads() > 1
                {
                    indices
                        .par_iter()
                        .zip(&rows.rows)
                        .with_min_len(16)
                        .map(row_value)
                        .collect()
                } else {
                    indices.iter().zip(&rows.rows).map(row_value).collect()
                },
            )
        }
        let dedup = match self {
            Self::Base(rows) => fold::<_, _, PARALLEL>(rows, indices, weights, native)?,
            Self::Challenge(rows) => fold::<_, _, PARALLEL>(rows, indices, weights, native)?,
        };
        // Expand to the original query sequence. Each repetition has its own beta.
        Some(
            addresses
                .iter()
                .map(|x| dedup[indices.binary_search(x).unwrap()])
                .collect(),
        )
    }
}

fn split_eq<E: Field>(point: &[E]) -> (Vec<E>, Vec<E>) {
    let (lo, hi) = point.split_at(point.len() / 2);
    (eq_table::<_, true>(lo), eq_table::<_, true>(hi))
}

/// Evaluate all commitment points with one scan and only half-sized tensors.
fn evaluate_many<F: Field, E: Field + Algebra<F>>(message: &[F], points: &[&[E]]) -> Vec<E> {
    let tables: Vec<_> = points.iter().map(|point| split_eq(point)).collect();
    let Some((lo, hi)) = tables.first() else {
        return Vec::new();
    };
    assert_eq!(message.len(), lo.len() * hi.len());
    message
        .par_chunks_exact(lo.len())
        .enumerate()
        .fold(
            || (vec![E::ZERO; tables.len()], vec![E::ZERO; tables.len()]),
            |(mut totals, mut partial), (row, chunk)| {
                partial.fill(E::ZERO);
                for (i, &x) in chunk.iter().enumerate() {
                    for (sum, (lo, _)) in partial.iter_mut().zip(&tables) {
                        *sum += lo[i] * x;
                    }
                }
                for ((total, &part), (_, hi)) in totals.iter_mut().zip(&partial).zip(&tables) {
                    *total += part * hi[row];
                }
                (totals, partial)
            },
        )
        .map(|(totals, _)| totals)
        .reduce(
            || vec![E::ZERO; tables.len()],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        )
}

fn shift_points<E: Sample>(t: &mut Transcript, stage: &Stage, root: Digest) -> Vec<Vec<E>> {
    t.bytes(b"next-oracle-root", &root);
    t.points(
        b"shift-ood-points",
        stage.shift_points,
        stage.k.ilog2() as usize,
    )
}

fn shift_batch<E: Sample>(t: &mut Transcript, stage: &Stage, ood: &[E]) -> (Vec<usize>, Vec<E>) {
    t.scalars(b"shift-ood-values", ood);
    let addresses = t.addresses(b"shift-query-addresses", stage.height, stage.queries);
    let beta = t.vector(b"shift-linear-batch", 1 + ood.len() + addresses.len());
    (addresses, beta)
}

fn terminal_addresses(t: &mut Transcript, stage: &Stage) -> Vec<usize> {
    t.addresses(b"terminal-query-addresses", stage.height, stage.queries)
}

fn combine<E: Field>(old: E, ood: &[E], queries: &[E], beta: &[E]) -> E {
    beta[0] * old + dot(&beta[1..1 + ood.len()], ood) + dot(&beta[1 + ood.len()..], queries)
}

fn dot<F: Field, E: Field + Algebra<F>>(weights: &[E], row: &[F]) -> E {
    debug_assert_eq!(weights.len(), row.len());
    weights.iter().zip(row).map(|(&a, &b)| a * b).sum()
}

struct EqTerm<E> {
    coeff: E,
    point: Vec<E>,
    consumed: usize,
}

impl<E: Field> EqTerm<E> {
    fn new(coeff: E, point: Vec<E>) -> Self {
        Self {
            coeff,
            point,
            consumed: 0,
        }
    }

    fn fold(&mut self, alpha: E, beta0: E) {
        let z = self.point[self.consumed];
        self.coeff *= beta0 * ((E::ONE - alpha) * (E::ONE - z) + alpha * z);
        self.consumed += 1;
    }
}

fn terminal_weight<F: Field, E: Field + Algebra<F> + BasedVectorSpace<F>>(
    code: &Code<F>,
    eq_terms: &[EqTerm<E>],
    native: &[(usize, E)],
    mode: VerifyMode,
) -> Vec<E> {
    let zero = || vec![E::ZERO; code.dimension()];
    let merge = |mut left: Vec<E>, right: Vec<E>| {
        for (l, r) in left.iter_mut().zip(right) {
            *l += r;
        }
        left
    };
    let add_eq = |terms: &[EqTerm<E>]| {
        let mut weight = zero();
        let mut table = zero();
        for term in terms {
            table[0] = term.coeff;
            let point = &term.point[term.consumed..];
            debug_assert_eq!(table.len(), 1 << point.len());
            for (bit, &a) in point.iter().enumerate() {
                let n = 1 << bit;
                let (low, high) = table[..2 * n].split_at_mut(n);
                for (l, h) in low.iter_mut().zip(high) {
                    *h = *l * a;
                    *l -= *h;
                }
            }
            for (w, &x) in weight.iter_mut().zip(&table) {
                *w += x;
            }
        }
        weight
    };
    // Scale during the recurrence and reuse one small table per task. The
    // terminal block does not need a parallel dispatch for each equality term.
    let eq = if eq_terms.len() > 16 && rayon::current_num_threads() > 1 {
        eq_terms.par_chunks(16).map(add_eq).reduce(zero, merge)
    } else {
        add_eq(eq_terms)
    };

    let code_weights = match mode {
        VerifyMode::Dedup => {
            // Accumulate with-replacement contributions in native address order.
            // G^T buckets is the same weighted sum of generator columns as below.
            let mut buckets = vec![E::ZERO; code.length()];
            for &(address, coeff) in native {
                buckets[address] += coeff;
            }
            code.transpose_encode(buckets)
        }
        VerifyMode::Naive => native
            .par_iter()
            .with_min_len(16)
            .fold(zero, |mut weight, &(address, coeff)| {
                for (w, x) in weight.iter_mut().zip(code.column(address)) {
                    *w += coeff * x;
                }
                weight
            })
            .reduce(zero, merge),
    };
    merge(eq, code_weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use p3_field::{PrimeCharacteristicRing, RawDataSerializable};

    #[test]
    fn paired_hfc_gust_pcs_roundtrip() {
        use hyperfold_pcs::params::{BaseCodeKind, BaseFieldKind, HyperFoldConfig};
        const SEED: [u8; 32] = [93; 32];
        const ROWS: &str = "test schema\ngoldilocks\t12\t0\t2048\t4096\t1\t0\t4096\t1850\t1850\t900\t3196\t4\t8\t2\t1\t2\t0\t2\t1\ngoldilocks\t12\t1\t256\t512\t16\t2\t8192\t257\t257\t100\t8092\t1\t7\t2,2,2\t0\t2\t0\t8\t0\nM127\t12\t0\t2048\t4096\t1\t0\t4096\t1850\t1850\t900\t3196\t4\t8\t2\t1\t1\t0\t2\t1\nM127\t12\t1\t256\t512\t16\t2\t8192\t228\t228\t100\t8092\t1\t7\t2,2,2\t0\t1\t0\t8\t0";

        fn check<F: Sample, E: Sample + ExtensionField<F>>(
            profile: Profile,
            code: Code<F>,
            native: HyperFoldConfig,
        ) {
            let chain = native.chain_id(&SEED, true);
            let ids = SetupIds {
                setup: [67; 32],
                native_chain: chain,
            };
            let pcs = Pcs::<F, E>::from_code(profile, &SEED, ids, code);
            let mut rng =
                blake3::Hasher::new_derive_key("Gust paired HFC completeness").finalize_xof();
            let message: Vec<_> = (0..4096).map(|_| F::sample(&mut rng)).collect();
            let point: Vec<_> = (0..12).map(|_| E::sample(&mut rng)).collect();
            let claim = dot(&eq_table::<_, false>(&point), &message);
            let (cm, data) = pcs.commit(message);
            let (proof, digest) = pcs.open(&data, &point, claim, Variant::Gust);
            let (reference, other_digest) = pcs.open(&data, &point, claim, Variant::Reencode);
            assert_eq!(other_digest, digest);
            assert_eq!(reference.to_bytes(), proof.to_bytes());
            assert_eq!(
                (cm.to_bytes().len(), proof.terminal_message().len()),
                (48, 256)
            );
            let proof = Proof::from_bytes(&proof.to_bytes()).unwrap();
            let checked = pcs
                .verify(&cm, &point, claim, &proof, VerifyMode::Dedup)
                .unwrap();
            assert_eq!((checked.transcript, checked.queries), (digest, 15));
            assert_eq!(pcs.native_chain_id(), chain);
        }
        let gold =
            HyperFoldConfig::testing(BaseFieldKind::Goldilocks, BaseCodeKind::Rs, 12, 8, 8, 2, 3)
                .unwrap();
        check::<Goldilocks, GoldExt2>(
            Profile::parse("goldilocks", 12, Rate::Inflated, 2, ROWS),
            Code::hfc_rs(gold, &SEED),
            gold,
        );
        let m127 = HyperFoldConfig::testing(BaseFieldKind::M127, BaseCodeKind::Qa, 12, 8, 8, 2, 2)
            .unwrap();
        check::<Mersenne127, Mersenne127>(
            Profile::parse("M127", 12, Rate::Inflated, 2, ROWS),
            Code::hfc_qa(m127, &SEED),
            m127,
        );
    }

    #[test]
    fn add_rs_binary_pcs_roundtrip() {
        type F = BinaryField64;
        type E = BinaryField128;
        // Correctness-only fixture with two 2-bit folds, not a ledger.
        let rows = "test schema\nbinary64\t12\t0\t1024\t2048\t1\t0\t2048\t1025\t1025\t513\t1535\t4\t8\t2,2\t1\t2\t0\t4\t1\nbinary64\t12\t1\t256\t512\t16\t2\t8192\t257\t257\t100\t8092\t1\t7\t2,2\t0\t2\t0\t4\t0";
        let profile = Profile::parse("binary64", 12, Rate::Inflated, 2, rows);
        let pcs = Pcs::<F, E>::setup_add_rs(profile, &[62; 32]);
        let mut rng = blake3::Hasher::new_derive_key("Gust Add-RS completeness").finalize_xof();
        let input: Vec<_> = (0..4096).map(|_| F::sample(&mut rng)).collect();
        let point: Vec<_> = (0..12).map(|_| E::sample(&mut rng)).collect();
        let mut table: Vec<_> = input.iter().copied().map(E::from).collect();
        for &x in &point {
            table = table
                .chunks_exact(2)
                .map(|p| (E::ONE - x) * p[0] + x * p[1])
                .collect();
        }
        let claim = table[0];
        assert_eq!(pcs.evaluate(&input, &point), claim);
        let (cm, data) = pcs.commit(input);
        let cm_bytes = cm.to_bytes();
        assert_eq!(cm_bytes.len(), 48);
        assert_eq!(8, sizeof_symbol(merkle::matrix(&data.tree).values[0]));
        let cm = Commitment::from_bytes(&cm_bytes, 1).unwrap();
        let (proof, digest) = pcs.open(&data, &point, claim, Variant::Gust);
        let bytes = proof.to_bytes();
        eprintln!(
            "Add-RS mu=12: commitment={} B, opening={} B",
            cm_bytes.len(),
            bytes.len()
        );
        let (other, _) = pcs.open(&data, &point, claim, Variant::Reencode);
        assert_eq!(bytes, other.to_bytes());
        let proof = Proof::from_bytes(&bytes).unwrap();
        assert_eq!(proof.terminal_message().len(), TERMINAL_K);
        assert_eq!(proof.to_bytes(), bytes);
        let verified = pcs
            .verify(&cm, &point, claim, &proof, VerifyMode::Dedup)
            .unwrap();
        assert_eq!((verified.transcript, verified.queries), (digest, 15));
        assert!(
            pcs.verify(&cm, &point, claim + E::ONE, &proof, VerifyMode::Dedup)
                .is_none()
        );

        fn sizeof_symbol<T: Sample>(x: T) -> usize {
            x.into_bytes().into_iter().count()
        }
    }

    #[test]
    fn add_rs128_two_open_wire_and_ownership() {
        type E = BinaryField128;
        // Two macro-stages, including real parity, at correctness-only size.
        let rows = "test schema\nbinary128\t12\t0\t1024\t2048\t1\t0\t2048\t1025\t1025\t513\t1535\t4\t8\t2,2\t1\t1\t0\t4\t1\nbinary128\t12\t1\t256\t512\t16\t2\t8192\t257\t257\t100\t8092\t1\t7\t2,2\t0\t1\t0\t4\t0";
        let profile = Profile::parse("binary128", 12, Rate::Inflated, 2, rows);
        let seed = [62; 32];
        let pcs = Binary128AddRs::setup_add_rs128(profile, &seed);
        let mut scalar = Binary128AddRs::setup_add_rs128(
            Profile::parse("binary128", 12, Rate::Inflated, 2, rows),
            &seed,
        );
        scalar.fill_parity = SparseParity::fill_parity;
        let s = &pcs.profile().stages[1];
        assert_eq!(
            pcs.parity[1].table_bytes(),
            (s.height - s.n) * s.w * (4 + 16)
        );
        let parity_seed = Binary128AddRs::table_seed(&seed, &pcs.setup_id(), b"stage-parity", 1);
        let mut tape = crate::fields::setup_tape(&parity_seed, b"parity", 1, s.n);
        let mut support = Vec::new();
        while support.len() < s.w {
            let r = crate::fields::read_u64(&mut tape) as usize & (s.n - 1);
            if !support.contains(&r) {
                support.push(r);
            }
        }
        for ((r, x), want) in pcs.parity[1].column_terms(s.n).zip(support) {
            let mut raw = [0; 16];
            tape.fill(&mut raw);
            assert_eq!(r, want);
            assert!(x.into_bytes().into_iter().eq(raw));
            assert!(raw[8..].iter().any(|&b| b != 0));
        }

        let mut rng =
            blake3::Hasher::new_derive_key("Gust BF128 Add-RS completeness").finalize_xof();
        let input: Vec<E> = (0..1 << 12).map(|_| E::sample(&mut rng)).collect();
        let message_ptr = input.as_ptr();
        let points: Vec<Vec<E>> = (0..2)
            .map(|_| (0..12).map(|_| E::sample(&mut rng)).collect())
            .collect();
        assert_ne!(points[0], points[1]);
        let (cm, data) = pcs.commit(input);
        assert_eq!(
            data.message.as_ptr(),
            message_ptr,
            "Commit consumes, not clones, the witness"
        );
        let matrix = merkle::matrix(&data.tree);
        let tree_ptr = matrix.values.as_ptr();
        assert_ne!(tree_ptr, message_ptr);
        assert_eq!(matrix.values.len(), 2 * data.message.len());
        assert_eq!(size_of_val(matrix.values.as_slice()), 2 * (1 << 12) * 16);
        let (_, commit_points) = pcs.commit_prefix(cm.root);
        let naive_eval = |point: &[E]| dot(&eq_table::<_, false>(point), &data.message);
        assert_eq!(cm.ood, [naive_eval(&commit_points[0])]);
        let cm_wire = cm.to_bytes();
        assert_eq!(cm_wire.len(), 48);
        let cm = Commitment::from_bytes(&cm_wire, 1).unwrap();

        let mut digests = Vec::new();
        for point in &points {
            let claim = naive_eval(point);
            assert_eq!(pcs.evaluate(&data.message, point), claim);
            let (proof, digest) = pcs.open(&data, point, claim, Variant::Gust);
            let (reference, reference_digest) = scalar.open(&data, point, claim, Variant::Reencode);
            assert_eq!(digest, reference_digest);
            let wire = proof.to_bytes();
            assert_eq!(reference.to_bytes(), wire);
            let Opening::Base(first) = &proof.stages[0].opening else {
                panic!("top opening")
            };
            // Read the actual proof prefix as untyped wire data up through first rows.
            let (stages, rest) = postcard::take_from_bytes::<usize>(&wire).unwrap();
            let (_, rest) = postcard::take_from_bytes::<Vec<beep::Message<E>>>(rest).unwrap();
            let (_, rest) = postcard::take_from_bytes::<Option<Digest>>(rest).unwrap();
            let (_, rest) = postcard::take_from_bytes::<Vec<[u8; 16]>>(rest).unwrap();
            let (tag, rest) = postcard::take_from_bytes::<u32>(rest).unwrap();
            let (raw, _) = postcard::take_from_bytes::<Vec<Vec<[u8; 16]>>>(rest).unwrap();
            assert_eq!((stages, tag, raw.len()), (2, 0, first.rows.len()));
            for (raw, row) in raw.iter().zip(&first.rows) {
                assert_eq!(raw.len(), 4);
                for (bytes, x) in raw.iter().zip(row) {
                    assert!(x.into_bytes().into_iter().eq(bytes.iter().copied()));
                }
            }
            assert!(raw.iter().flatten().any(|x| x[8..].iter().any(|&b| b != 0)));
            assert_eq!(proof.terminal_message().len(), 256);
            let terminal: Vec<_> = proof
                .terminal_message()
                .iter()
                .flat_map(|x| x.into_bytes())
                .collect();
            assert_eq!(terminal.len(), 4096);
            assert_eq!(&wire[wire.len() - 4098..wire.len() - 4096], &[0x80, 0x02]);
            assert!(wire.ends_with(&terminal));

            let proof = Proof::from_bytes(&wire).unwrap();
            assert_eq!(proof.to_bytes(), wire);
            let mut visits = [0; 2];
            let checked = pcs
                .verify_with_query_visits(&cm, point, claim, &proof, VerifyMode::Dedup, &mut visits)
                .unwrap();
            let naive = scalar
                .verify(&cm, point, claim, &proof, VerifyMode::Naive)
                .unwrap();
            assert_eq!(checked.terminal_weights, naive.terminal_weights);
            assert_eq!(
                (checked.transcript, checked.queries, checked.hashes),
                (naive.transcript, naive.queries, naive.hashes)
            );
            assert_eq!(
                (checked.transcript, checked.queries, visits),
                (digest, 15, [8, 7])
            );
            assert!(
                proof
                    .opened_rows()
                    .into_iter()
                    .zip(visits)
                    .all(|(unique, draws)| unique > 0 && unique <= draws)
            );
            assert_eq!(merkle::matrix(&data.tree).values.as_ptr(), tree_ptr);
            assert_eq!(data.message.as_ptr(), message_ptr);
            digests.push(digest);
        }
        assert_ne!(digests[0], digests[1]);
    }

    #[test]
    fn terminal_weight_matches_naive() {
        type E = BinaryField128;
        let mut tape = blake3::Hasher::new_derive_key("Gust terminal transpose").finalize_xof();
        let code = Code::add_rs(256);
        let eq_terms: Vec<_> = (0..34)
            .map(|i| {
                let mut point: Vec<_> = (0..8 + i % 3).map(|_| E::sample(&mut tape)).collect();
                point[7 + i % 3] = if i % 2 == 0 { E::ZERO } else { E::ONE };
                EqTerm {
                    coeff: E::sample(&mut tape),
                    point,
                    consumed: i % 3,
                }
            })
            .collect();
        let native: Vec<_> = (0..1100).map(|i| (i % 512, E::sample(&mut tape))).collect();
        let mut expected = vec![E::ZERO; 256];
        for term in &eq_terms {
            for (w, x) in expected
                .iter_mut()
                .zip(eq_table::<_, false>(&term.point[term.consumed..]))
            {
                *w += term.coeff * x;
            }
        }
        for &(address, c) in &native {
            for (w, x) in expected.iter_mut().zip(code.column(address)) {
                *w += c * x;
            }
        }
        assert_eq!(
            terminal_weight(&code, &eq_terms, &native, VerifyMode::Dedup),
            expected
        );
        assert_eq!(
            terminal_weight(&code, &eq_terms, &native, VerifyMode::Naive),
            expected
        );
    }

    #[test]
    fn commit_ood_split_eq_matches_naive() {
        for count in [0, 2] {
            // A one-stage correctness-only profile, not a security ledger row.
            let table = if count == 2 {
                "test schema\ngoldilocks\t9\t0\t256\t512\t1\t0\t512\t257\t257\t140\t372\t4\t8\t2\t0\t2\t0\t2\t2"
            } else {
                "test schema\ngoldilocks\t9\t0\t256\t512\t1\t0\t512\t257\t257\t127\t385\t1\t8\t2\t0\t2\t0\t2\t0"
            };
            let profile = Profile::parse("goldilocks", 9, Rate::Inflated, 2, table);
            let pcs = Pcs::<Goldilocks, GoldExt2>::set_up(profile, &[21; 32], RS, |p, _| {
                Code::rs(p.stages[0].k)
            });
            let mut reader = blake3::Hasher::new_derive_key("Gust OOD correctness").finalize_xof();
            let message = (0..512).map(|_| Goldilocks::sample(&mut reader)).collect();
            let (cm, data) = pcs.commit(message);
            let (_, points) = pcs.commit_prefix(cm.root);
            let eval = |point: &[GoldExt2]| dot(&eq_table::<_, false>(point), &data.message);
            assert_eq!(cm.ood, points.iter().map(|p| eval(p)).collect::<Vec<_>>());
            let wire = cm.to_bytes();
            assert_eq!(wire.len(), 32 + count * GoldExt2::NUM_BYTES);
            let cm = Commitment::from_bytes(&wire, count).unwrap();
            assert!(Commitment::<GoldExt2>::from_bytes(&wire, count + 1).is_err());
            let point: Vec<_> = (0..9).map(|_| GoldExt2::sample(&mut reader)).collect();
            let value = eval(&point);
            let (_, terms, claim) = pcs.opening_prefix(&cm, &point, value);
            assert_eq!(terms.len(), 1 + count);
            assert_eq!(terms[0].coeff, GoldExt2::ONE);
            let mut expected = vec![GoldExt2::ZERO; data.message.len()];
            for term in &terms {
                for (w, eq) in expected.iter_mut().zip(eq_table::<_, false>(&term.point)) {
                    *w += term.coeff * eq;
                }
            }
            let rank = terms
                .iter()
                .map(|term| RankOne::equality(&data.message, &term.point, 2, term.coeff));
            assert_eq!(rank.map(|term| term.value()).sum::<GoldExt2>(), claim);
            assert_eq!(claim, dot(&expected, &data.message));
            let (proof, digest) = pcs.open(&data, &point, value, Variant::Gust);
            assert_eq!(
                pcs.verify(&cm, &point, value, &proof, VerifyMode::Dedup)
                    .unwrap()
                    .transcript,
                digest
            );
            if count != 0 {
                let mut changed = cm.clone();
                changed.ood[0] += GoldExt2::ONE;
                assert!(
                    pcs.verify(&changed, &point, value, &proof, VerifyMode::Dedup)
                        .is_none()
                );
            }
        }
    }
}
