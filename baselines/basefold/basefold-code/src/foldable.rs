//! Foldable-code parameters and the first commit-only encoding path.

use core::fmt;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::time::{SystemTime, UNIX_EPOCH};

use basefold_field::traits::BfElement;
use rayon::prelude::*;

use crate::deterministic::{make_deterministic_element, DeterministicField, DeterministicSeed};

const DIAG_T_UNIT_RESAMPLE_LIMIT: u64 = 256;

/// Errors returned by the Phase 2 foldable-code port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FoldableError {
    /// `c` must be positive.
    InvalidC,
    /// `k0` must be a positive power of two.
    InvalidK0,
    /// `zeta` must be a unit.
    InvalidZeta,
    /// `1 - zeta` must be a unit.
    InvalidOneMinusZeta,
    /// The requested foldable-code lengths do not fit in `usize`.
    LengthOverflow,
    /// Message length does not match `k0 * 2^d`.
    WrongMessageLength { expected: usize, actual: usize },
    /// `G0` does not have the expected `k0 x (c * k0)` shape.
    InvalidG0Shape {
        expected_rows: usize,
        expected_cols: usize,
        actual_rows: usize,
        actual_cols: usize,
    },
    /// `diag_T` does not contain exactly `d` levels.
    InvalidDiagTDepth { expected: usize, actual: usize },
    /// A `diag_T[level]` vector does not have the expected length.
    InvalidDiagTShape {
        level: usize,
        expected: usize,
        actual: usize,
    },
    /// A `diag_T[level][index]` entry is invalid for folding.
    InvalidDiagTEntry { level: usize, index: usize },
}

impl fmt::Display for FoldableError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidC => formatter.write_str("c must be positive"),
            Self::InvalidK0 => formatter.write_str("k0 must be a positive power of two"),
            Self::InvalidZeta => formatter.write_str("zeta must be a unit"),
            Self::InvalidOneMinusZeta => formatter.write_str("1 - zeta must be a unit"),
            Self::LengthOverflow => formatter.write_str("foldable-code length overflow"),
            Self::WrongMessageLength { expected, actual } => {
                write!(
                    formatter,
                    "wrong message length: expected {expected}, got {actual}"
                )
            }
            Self::InvalidG0Shape {
                expected_rows,
                expected_cols,
                actual_rows,
                actual_cols,
            } => write!(
                formatter,
                "wrong G0 shape: expected {expected_rows}x{expected_cols}, got {actual_rows}x{actual_cols}"
            ),
            Self::InvalidDiagTDepth { expected, actual } => write!(
                formatter,
                "wrong diag_T depth: expected {expected}, got {actual}"
            ),
            Self::InvalidDiagTShape {
                level,
                expected,
                actual,
            } => write!(
                formatter,
                "wrong diag_T[{level}] length: expected {expected}, got {actual}"
            ),
            Self::InvalidDiagTEntry { level, index } => write!(
                formatter,
                "invalid diag_T[{level}][{index}]: entries must be units"
            ),
        }
    }
}

impl std::error::Error for FoldableError {}

/// Parameters validated by [`build_foldable_params`]. The generator and
/// twists are read-only so their dimensions and derived data stay valid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldableCodeParams<F> {
    c: usize,
    k0: usize,
    d: usize,
    zeta: F,
    message_len: usize,
    codeword_len: usize,
    g0: Vec<Vec<F>>,
    parity_transposed: Option<Vec<F>>,
    diag_t: Vec<Vec<F>>,
    uniform_diagonals: Vec<bool>,
}

impl<F: BfElement> FoldableCodeParams<F> {
    /// Code expansion factor.
    pub fn c(&self) -> usize {
        self.c
    }

    /// Bottom message dimension.
    pub fn k0(&self) -> usize {
        self.k0
    }

    /// Number of folding levels.
    pub fn d(&self) -> usize {
        self.d
    }

    /// Folding parameter `zeta`.
    pub fn zeta(&self) -> F {
        self.zeta
    }

    /// Diagonal twist vectors `T_0 .. T_{d-1}`.
    pub fn diag_t(&self) -> &[Vec<F>] {
        &self.diag_t
    }

    /// Common twist value if the given level exists and is uniform.
    pub fn uniform_twist(&self, level: usize) -> Option<F> {
        self.uniform_diagonals
            .get(level)
            .copied()
            .filter(|&uniform| uniform)
            .map(|_| self.diag_t[level][0])
    }

    /// Generator rows in native message order.
    pub fn g0(&self) -> &[Vec<F>] {
        &self.g0
    }

    /// Materialized base-field entries in the generator and its parity cache.
    pub fn base_table_bytes(&self) -> usize {
        self.g0
            .iter()
            .map(|row| core::mem::size_of_val(row.as_slice()))
            .sum::<usize>()
            + self
                .parity_transposed
                .as_deref()
                .map_or(0, core::mem::size_of_val)
    }

    /// Encodes one bottom block, also when the symbols are in the challenge extension.
    pub fn encode_g0_block<E: BfElement>(
        &self,
        msg: &[E],
        out: &mut [E],
        mul_base: impl Fn(E, F) -> E,
    ) {
        let k0 = self.g0.len();
        assert_eq!(msg.len(), k0);
        assert_eq!(out.len(), self.g0[0].len());
        if let Some(parity) = &self.parity_transposed {
            out[..k0].copy_from_slice(msg);
            for (slot, column) in out[k0..].iter_mut().zip(parity.chunks_exact(k0)) {
                *slot = msg
                    .iter()
                    .zip(column)
                    .fold(E::zero(), |acc, (&m, &p)| acc + mul_base(m, p));
            }
        } else {
            for (column, slot) in out.iter_mut().enumerate() {
                *slot = msg
                    .iter()
                    .zip(&self.g0)
                    .fold(E::zero(), |acc, (&m, row)| acc + mul_base(m, row[column]));
            }
        }
    }
}

fn checked_pow2(exponent: usize) -> Result<usize, FoldableError> {
    if exponent >= usize::BITS as usize {
        return Err(FoldableError::LengthOverflow);
    }
    Ok(1_usize << exponent)
}

fn level_length(c: usize, k0: usize, level: usize) -> Result<usize, FoldableError> {
    c.checked_mul(k0)
        .and_then(|n0| {
            checked_pow2(level)
                .ok()
                .and_then(|pow2| n0.checked_mul(pow2))
        })
        .ok_or(FoldableError::LengthOverflow)
}

/// Builds the default `diag_T` path where every twist is one.
pub fn build_all_ones_diag_t<F: BfElement>(
    c: usize,
    k0: usize,
    d: usize,
) -> Result<Vec<Vec<F>>, FoldableError> {
    let mut diag_t = Vec::with_capacity(d);
    for level in 0..d {
        diag_t.push(vec![F::one(); level_length(c, k0, level)?]);
    }
    Ok(diag_t)
}

/// Builds reproducible non-trivial diagonal twists for benchmarking explicit
/// `diag_T` support without relying on Rust prove/verify self-consistency.
pub fn build_deterministic_nontrivial_diag_t<F: DeterministicField>(
    c: usize,
    k0: usize,
    d: usize,
    zeta: F,
    seed: DeterministicSeed,
) -> Result<Vec<Vec<F>>, FoldableError> {
    if !zeta.is_unit() {
        return Err(FoldableError::InvalidZeta);
    }
    if !(F::one() - zeta).is_unit() {
        return Err(FoldableError::InvalidOneMinusZeta);
    }

    let mut diag_t = Vec::with_capacity(d);
    for level in 0..d {
        let len = level_length(c, k0, level)?;
        let mut diag = Vec::with_capacity(len);
        for index in 0..len {
            let sample_seed = seed
                .xor(0xd1a6_7e5e_d15a_600d)
                .xor((level as u64) << 32)
                .xor(index as u64);
            let entry = deterministic_unit::<F>(sample_seed, level, index)?;
            diag.push(entry);
        }
        diag_t.push(diag);
    }

    if diag_t
        .iter()
        .all(|diag| diag.iter().copied().all(|entry| entry == F::one()))
    {
        if let Some(first) = diag_t.first_mut().and_then(|diag| diag.first_mut()) {
            *first = zeta;
        }
    }

    Ok(diag_t)
}

fn deterministic_unit<F: DeterministicField>(
    seed: DeterministicSeed,
    level: usize,
    index: usize,
) -> Result<F, FoldableError> {
    for attempt in 0..DIAG_T_UNIT_RESAMPLE_LIMIT {
        let entry = make_deterministic_element::<F>(seed.xor(attempt));
        if entry.is_unit() {
            return Ok(entry);
        }
    }
    Err(FoldableError::InvalidDiagTEntry { level, index })
}

/// Samples a runtime seed for non-reproducible `diag_T` experiments.
///
/// This is intentionally separate from the deterministic benchmark profile:
/// callers that need reproducible sweeps should store and pass an explicit
/// [`DeterministicSeed`] instead.
pub fn sample_runtime_diag_t_seed() -> DeterministicSeed {
    let state = RandomState::new();
    let mut hasher = state.build_hasher();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    hasher.write(&nanos.to_le_bytes());
    hasher.write(&std::process::id().to_le_bytes());
    DeterministicSeed::new(hasher.finish())
}

/// Builds non-trivial diagonal twists from a runtime-random seed and returns
/// that seed so the exact sample can still be replayed if needed.
pub fn build_runtime_random_nontrivial_diag_t<F: DeterministicField>(
    c: usize,
    k0: usize,
    d: usize,
    zeta: F,
) -> Result<(Vec<Vec<F>>, DeterministicSeed), FoldableError> {
    let seed = sample_runtime_diag_t_seed();
    let diag_t = build_deterministic_nontrivial_diag_t(c, k0, d, zeta, seed)?;
    Ok((diag_t, seed))
}

fn is_k0_eq1_default_g0<F: BfElement>(params: &FoldableCodeParams<F>) -> bool {
    if params.g0.len() != 1 || params.g0[0].len() != params.c {
        return false;
    }

    if params.g0[0][0] != F::one() {
        return false;
    }
    if params.c >= 2 && params.g0[0][1] != params.zeta {
        return false;
    }

    params.g0[0]
        .iter()
        .skip(2)
        .copied()
        .all(|entry| entry == F::one())
}

/// Builds the current benchmark parameter shape for `k0 = 1`.
pub fn build_foldable_params_k0_eq1<F: BfElement>(
    c: usize,
    d: usize,
    zeta: F,
) -> Result<FoldableCodeParams<F>, FoldableError> {
    let mut g0 = vec![vec![F::one(); c]];
    if c > 1 {
        g0[0][1] = zeta;
    }

    let diag_t = build_all_ones_diag_t(c, 1, d)?;

    build_foldable_params(c, 1, d, zeta, g0, diag_t)
}

/// Builds foldable-code parameters from explicit `G0` and diagonal twists.
pub fn build_foldable_params<F: BfElement>(
    c: usize,
    k0: usize,
    d: usize,
    zeta: F,
    g0: Vec<Vec<F>>,
    diag_t: Vec<Vec<F>>,
) -> Result<FoldableCodeParams<F>, FoldableError> {
    if c == 0 {
        return Err(FoldableError::InvalidC);
    }
    if k0 == 0 || !k0.is_power_of_two() {
        return Err(FoldableError::InvalidK0);
    }
    if !zeta.is_unit() {
        return Err(FoldableError::InvalidZeta);
    }
    if !(F::one() - zeta).is_unit() {
        return Err(FoldableError::InvalidOneMinusZeta);
    }

    let n0 = level_length(c, k0, 0)?;
    let actual_rows = g0.len();
    let actual_cols = g0.first().map_or(0, Vec::len);
    if actual_rows != k0 || g0.iter().any(|row| row.len() != n0) {
        return Err(FoldableError::InvalidG0Shape {
            expected_rows: k0,
            expected_cols: n0,
            actual_rows,
            actual_cols,
        });
    }
    if diag_t.len() != d {
        return Err(FoldableError::InvalidDiagTDepth {
            expected: d,
            actual: diag_t.len(),
        });
    }

    let mut uniform_diagonals = Vec::with_capacity(d);
    for (level, diag) in diag_t.iter().enumerate() {
        let expected = level_length(c, k0, level)?;
        if diag.len() != expected {
            return Err(FoldableError::InvalidDiagTShape {
                level,
                expected,
                actual: diag.len(),
            });
        }
        // Record uniformity during the unit check, not at each encode/open.
        let first = diag[0];
        let mut uniform = true;
        for (index, &entry) in diag.iter().enumerate() {
            if !entry.is_unit() {
                return Err(FoldableError::InvalidDiagTEntry { level, index });
            }
            uniform = uniform && entry == first;
        }
        uniform_diagonals.push(uniform);
    }
    let message_len = level_length(1, k0, d)?;
    let codeword_len = level_length(c, k0, d)?;
    let parity_transposed = (k0 > 1
        && g0.iter().enumerate().all(|(row, entries)| {
            entries[..k0]
                .iter()
                .enumerate()
                .all(|(col, &x)| x == if row == col { F::one() } else { F::zero() })
        }))
    .then(|| {
        (k0..n0)
            .flat_map(|col| g0.iter().map(move |row| row[col]))
            .collect()
    });
    Ok(FoldableCodeParams {
        c,
        k0,
        d,
        zeta,
        message_len,
        codeword_len,
        g0,
        parity_transposed,
        diag_t,
        uniform_diagonals,
    })
}

/// Returns the validated `k_d = k0 * 2^d`. Retains the fallible API for callers.
pub fn message_length<F: BfElement>(
    params: &FoldableCodeParams<F>,
) -> Result<usize, FoldableError> {
    Ok(params.message_len)
}

/// Returns the validated `n_d = c * k_d`. Retains the fallible API for callers.
pub fn codeword_length<F: BfElement>(
    params: &FoldableCodeParams<F>,
) -> Result<usize, FoldableError> {
    Ok(params.codeword_len)
}

/// Encodes a message through the foldable-code recursion.
pub fn encode_foldable<F: BfElement + Send + Sync>(
    msg: &[F],
    params: &FoldableCodeParams<F>,
) -> Result<Vec<F>, FoldableError> {
    let kd = params.message_len;
    if msg.len() != kd {
        return Err(FoldableError::WrongMessageLength {
            expected: kd,
            actual: msg.len(),
        });
    }

    let mut out = vec![F::zero(); params.codeword_len];

    if params.k0 == 1 && is_k0_eq1_default_g0(params) {
        let c = params.c;
        let zeta = params.zeta;
        out.par_chunks_mut(c)
            .zip(msg.par_iter().copied())
            .for_each(|(chunk, message_value)| {
                chunk[0] = message_value;
                if c >= 2 {
                    chunk[1] = zeta * message_value;
                }
                for entry in &mut chunk[2..] {
                    *entry = message_value;
                }
            });
    } else {
        let k0 = params.k0;
        let n0 = params.g0[0].len();
        out.par_chunks_mut(n0)
            .zip(msg.par_chunks(k0))
            .for_each(|(code_block, msg_block)| {
                params.encode_g0_block(msg_block, code_block, |x, y| x * y)
            });
    }

    for (level, twist) in params.diag_t.iter().enumerate() {
        let block_len = twist.len();
        let new_block_len = 2 * block_len;
        let twist_is_all_ones = params.uniform_twist(level) == Some(F::one());
        let zeta = params.zeta;
        out.par_chunks_mut(new_block_len).for_each(|chunk| {
            let (left, right) = chunk.split_at_mut(block_len);
            if twist_is_all_ones {
                for (left_slot, right_slot) in left.iter_mut().zip(right.iter_mut()) {
                    let code_left = *left_slot;
                    let code_right = *right_slot;
                    *left_slot = code_left + code_right;
                    *right_slot = code_left + (zeta * code_right);
                }
            } else {
                for ((left_slot, right_slot), twist_value) in left
                    .iter_mut()
                    .zip(right.iter_mut())
                    .zip(twist.iter().copied())
                {
                    let code_left = *left_slot;
                    let code_right = *right_slot;
                    let twisted_right = twist_value * code_right;
                    *left_slot = code_left + twisted_right;
                    *right_slot = code_left + (zeta * twisted_right);
                }
            }
        });
    }

    Ok(out)
}
