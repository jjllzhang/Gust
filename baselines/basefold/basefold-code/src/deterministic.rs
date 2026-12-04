//! Deterministic inputs for Rust benchmark and release runs.

use basefold_field::traits::BfElement;
#[cfg(feature = "non-prime")]
use basefold_field::{
    galois_ring::GaloisRing2kConfig, BinaryTowerField128, BinaryTowerField64, GaloisRing2k,
};
use basefold_field::{GoldilocksField, Mersenne127Field};

const SPLITMIX64_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const SPLITMIX64_MUL_1: u64 = 0xbf58_476d_1ce4_e5b9;
const SPLITMIX64_MUL_2: u64 = 0x94d0_49bb_1331_11eb;
const PHASE0_POINT_DOMAIN_XOR: u64 = 0xdead_beef;
const POINT_ELEMENT_OFFSET: u64 = 0x1234_5678;
const POINT_ELEMENT_STRIDE: u64 = 0x9e37_79b9;

/// Seed wrapper for deterministic input generation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct DeterministicSeed(pub u64);

impl DeterministicSeed {
    /// Builds a deterministic seed from its raw `u64` value.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Returns the underlying raw seed.
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Applies XOR-based domain separation.
    pub const fn xor(self, value: u64) -> Self {
        Self(self.0 ^ value)
    }

    /// Derives the deterministic point seed (`seed ^ 0xdeadbeef`).
    pub const fn point_domain(self) -> Self {
        self.xor(PHASE0_POINT_DOMAIN_XOR)
    }
}

/// Local helper trait for deterministic benchmark inputs.
pub trait DeterministicField: BfElement {
    /// Builds one deterministic field element from the provided seed.
    fn deterministic_element(seed: DeterministicSeed) -> Self;
}

#[cfg(feature = "non-prime")]
impl DeterministicField for BinaryTowerField64 {
    fn deterministic_element(seed: DeterministicSeed) -> Self {
        let mut raw = 0_u64;
        with_deterministic_coefficients(64, seed, |index, coefficient| {
            if coefficient != 0 {
                raw |= 1_u64 << index;
            }
        });
        Self::from_raw(raw)
    }
}

#[cfg(feature = "non-prime")]
impl DeterministicField for BinaryTowerField128 {
    fn deterministic_element(seed: DeterministicSeed) -> Self {
        let mut raw = 0_u128;
        with_deterministic_coefficients(128, seed, |index, coefficient| {
            if coefficient != 0 {
                raw |= 1_u128 << index;
            }
        });
        Self::from_raw(raw)
    }
}

impl DeterministicField for GoldilocksField {
    fn deterministic_element(seed: DeterministicSeed) -> Self {
        let seed = deterministic_prime_coefficient_seed(seed, 0);
        Self::from_canonical_u64(deterministic_residue_mod_u64(seed, Self::MODULUS))
    }
}

impl DeterministicField for Mersenne127Field {
    fn deterministic_element(seed: DeterministicSeed) -> Self {
        let seed = deterministic_prime_coefficient_seed(seed, 0);
        Self::from_canonical_u128(deterministic_residue_mod_u128(seed, Self::MODULUS))
    }
}

#[cfg(feature = "non-prime")]
impl<Config, const K: u32, const R: usize> DeterministicField for GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig + Send + Sync,
{
    fn deterministic_element(seed: DeterministicSeed) -> Self {
        let mut coefficients = [0; R];
        let modulus = two_power_modulus(K);
        with_deterministic_coefficient_seeds(R, seed, |index, coefficient_seed| {
            coefficients[index] = deterministic_residue_mod_u64(coefficient_seed, modulus);
        });
        Self::from_coefficients(coefficients)
    }
}

/// Returns the default deterministic seed.
pub const fn placeholder_seed() -> DeterministicSeed {
    DeterministicSeed::new(0)
}

/// SplitMix64 core used by deterministic release input generation.
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(SPLITMIX64_GAMMA);
    x = (x ^ (x >> 30)).wrapping_mul(SPLITMIX64_MUL_1);
    x = (x ^ (x >> 27)).wrapping_mul(SPLITMIX64_MUL_2);
    x ^ (x >> 31)
}

fn deterministic_residue_mod_2(seed: DeterministicSeed) -> u8 {
    // The release bit generator emits one SplitMix64 block before reducing
    // modulo two, so the residue is its low bit.
    (splitmix64(seed.raw().wrapping_add(SPLITMIX64_GAMMA)) & 1) as u8
}

fn deterministic_residue_mod_u64(seed: DeterministicSeed, modulus: u64) -> u64 {
    let mut x = seed.raw();
    let mut value = 0_u128;
    let bits = u64::BITS as usize - modulus.leading_zeros() as usize;
    let blocks = bits.div_ceil(64).max(1);
    for index in 0..blocks {
        x = splitmix64(x.wrapping_add(SPLITMIX64_GAMMA).wrapping_add(index as u64));
        value = (value << 64) | u128::from(x);
    }
    (value % u128::from(modulus)) as u64
}

#[cfg(feature = "non-prime")]
fn two_power_modulus(k: u32) -> u64 {
    assert!(
        (1..63).contains(&k),
        "deterministic GaloisRing2k sampling supports 1 <= k < 63"
    );
    1_u64 << k
}

fn deterministic_residue_mod_u128(seed: DeterministicSeed, modulus: u128) -> u128 {
    let mut x = seed.raw();
    let mut value = 0_u128;
    let bits = u128::BITS as usize - modulus.leading_zeros() as usize;
    let blocks = bits.div_ceil(64).max(1);
    for index in 0..blocks {
        x = splitmix64(x.wrapping_add(SPLITMIX64_GAMMA).wrapping_add(index as u64));
        value = (value << 64) | u128::from(x);
    }
    value % modulus
}

fn deterministic_prime_coefficient_seed(
    seed: DeterministicSeed,
    coefficient_index: u64,
) -> DeterministicSeed {
    let mut x = splitmix64(seed.raw());
    x = splitmix64(x.wrapping_add(coefficient_index));
    DeterministicSeed::new(x ^ (coefficient_index << 32))
}

fn with_deterministic_coefficients(
    coefficient_degree: usize,
    seed: DeterministicSeed,
    mut visit: impl FnMut(usize, u8),
) {
    with_deterministic_coefficient_seeds(coefficient_degree, seed, |index, residue_seed| {
        visit(index, deterministic_residue_mod_2(residue_seed));
    });
}

fn with_deterministic_coefficient_seeds(
    coefficient_degree: usize,
    seed: DeterministicSeed,
    mut visit: impl FnMut(usize, DeterministicSeed),
) {
    let mut x = splitmix64(seed.raw());

    for coefficient_index in 0..coefficient_degree {
        x = splitmix64(x.wrapping_add(coefficient_index as u64));
        let residue_seed = DeterministicSeed::new(x ^ ((coefficient_index as u64) << 32));
        visit(coefficient_index, residue_seed);
    }
}

/// Builds one deterministic coefficient row in little-endian bit order.
pub fn make_deterministic_element_bits(
    coefficient_degree: usize,
    seed: DeterministicSeed,
) -> Vec<u8> {
    let mut coefficients = vec![0_u8; coefficient_degree];
    with_deterministic_coefficients(coefficient_degree, seed, |index, coefficient| {
        coefficients[index] = coefficient;
    });
    coefficients
}

/// Builds a deterministic field element from the raw bits supported by `F`.
pub fn make_deterministic_element<F: DeterministicField>(seed: DeterministicSeed) -> F {
    F::deterministic_element(seed)
}

/// Builds deterministic coefficient rows in little-endian bit order.
pub fn make_deterministic_coefficients_bits(
    coefficient_count: usize,
    coefficient_degree: usize,
    seed: DeterministicSeed,
) -> Vec<Vec<u8>> {
    (0..coefficient_count)
        .map(|index| make_deterministic_element_bits(coefficient_degree, seed.xor(index as u64)))
        .collect()
}

/// Builds deterministic monomial coefficients as Rust field elements.
pub fn make_deterministic_coefficients<F: DeterministicField>(
    coefficient_count: usize,
    seed: DeterministicSeed,
) -> Vec<F> {
    (0..coefficient_count)
        .map(|index| make_deterministic_element::<F>(seed.xor(index as u64)))
        .collect()
}

/// Builds deterministic point rows in little-endian bit order.
pub fn make_deterministic_point_bits(
    dimension: usize,
    coefficient_degree: usize,
    seed: DeterministicSeed,
) -> Vec<Vec<u8>> {
    (0..dimension)
        .map(|index| {
            make_deterministic_element_bits(
                coefficient_degree,
                DeterministicSeed::new(
                    seed.raw()
                        .wrapping_add(POINT_ELEMENT_OFFSET)
                        .wrapping_add((index as u64).wrapping_mul(POINT_ELEMENT_STRIDE)),
                ),
            )
        })
        .collect()
}

/// Builds a deterministic multilinear evaluation point.
pub fn make_deterministic_point<F: DeterministicField>(
    dimension: usize,
    seed: DeterministicSeed,
) -> Vec<F> {
    (0..dimension)
        .map(|index| {
            make_deterministic_element::<F>(DeterministicSeed::new(
                seed.raw()
                    .wrapping_add(POINT_ELEMENT_OFFSET)
                    .wrapping_add((index as u64).wrapping_mul(POINT_ELEMENT_STRIDE)),
            ))
        })
        .collect()
}
