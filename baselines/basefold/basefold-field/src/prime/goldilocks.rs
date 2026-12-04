//! Goldilocks `GF(2^64 - 2^32 + 1)` for the `field-prime64-ext` path.

use core::fmt::{Debug, Formatter, Result as FmtResult};
use core::ops::{Add, Mul, Neg, Sub};

use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_goldilocks::Goldilocks;

use crate::encoding::ArkCanonicalBytes;
use crate::traits::{BfEncodedElement, BfFieldElement, BfPrimeField, BfRingElement};

/// Goldilocks `GF(2^64 - 2^32 + 1)` with canonical `u64` representatives.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct GoldilocksField(Goldilocks);

impl GoldilocksField {
    /// Prime modulus `2^64 - 2^32 + 1`.
    pub const MODULUS: u64 = 18_446_744_069_414_584_321;

    /// Builds a field element from an integer reduced modulo `p`.
    pub fn from_canonical_u64(raw: u64) -> Self {
        Self(Goldilocks::new(raw))
    }

    /// Returns the canonical integer representative.
    pub fn raw(self) -> u64 {
        self.0.as_canonical_u64()
    }

    pub(crate) fn ark_canonical_limb(self) -> [u8; 8] {
        // The native transcript keeps Ark SmallFp's Montgomery limb.
        // R = 2^64 mod p.
        const ARK_MONTGOMERY_R: Goldilocks = Goldilocks::new(0xffff_ffff);
        (self.0 * ARK_MONTGOMERY_R).as_canonical_u64().to_le_bytes()
    }

    /// Returns the BaseFold `zeta`, which is `-1 mod p` for the prime path.
    pub fn foldable_zeta() -> Self {
        Self(Goldilocks::NEG_ONE)
    }
}

impl From<Goldilocks> for GoldilocksField {
    fn from(value: Goldilocks) -> Self {
        Self(value)
    }
}

impl From<GoldilocksField> for Goldilocks {
    fn from(value: GoldilocksField) -> Self {
        value.0
    }
}

impl Debug for GoldilocksField {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_tuple("GoldilocksField").field(&self.raw()).finish()
    }
}

impl From<u64> for GoldilocksField {
    fn from(value: u64) -> Self {
        Self::from_canonical_u64(value)
    }
}

impl Add for GoldilocksField {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

impl Sub for GoldilocksField {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0 - rhs.0)
    }
}

impl Neg for GoldilocksField {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self(-self.0)
    }
}

impl Mul for GoldilocksField {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self(self.0 * rhs.0)
    }
}

impl BfRingElement for GoldilocksField {
    fn zero() -> Self {
        Self(Goldilocks::ZERO)
    }

    fn one() -> Self {
        Self(Goldilocks::ONE)
    }

    fn is_zero(self) -> bool {
        self.0.is_zero()
    }

    fn inverse_unit(self) -> Option<Self> {
        self.0.try_inverse().map(Self)
    }
}

impl BfEncodedElement for GoldilocksField {
    const FIXED_MERKLE_WIDTH: usize = 8;

    fn transcript_coefficients(self) -> Vec<Vec<u8>> {
        vec![self.ark_canonical_bytes()]
    }

    fn fixed_merkle_bytes(self) -> Vec<u8> {
        self.raw().to_le_bytes().to_vec()
    }

    fn append_fixed_merkle_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.raw().to_le_bytes());
    }
}

impl BfFieldElement for GoldilocksField {}

impl ArkCanonicalBytes for GoldilocksField {
    fn ark_canonical_bytes(&self) -> Vec<u8> {
        self.ark_canonical_limb().to_vec()
    }
}

impl BfPrimeField for GoldilocksField {
    const MODULUS_BITS: usize = 64;

    fn foldable_zeta() -> Self {
        Self::foldable_zeta()
    }
}
