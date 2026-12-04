//! Mersenne `GF(2^127 - 1)` for the `field-prime128-ext` path.

use core::fmt::{Debug, Formatter, Result as FmtResult};
use core::ops::{Add, Mul, Neg, Sub};

use gust_m127::Mersenne127;
use p3_field::{Field, PrimeCharacteristicRing};

use crate::encoding::ArkCanonicalBytes;
use crate::traits::{BfEncodedElement, BfFieldElement, BfPrimeField, BfRingElement};

/// Mersenne `GF(2^127 - 1)` with canonical `u128` representatives.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Mersenne127Field(Mersenne127);

impl Mersenne127Field {
    /// Prime modulus `2^127 - 1`.
    pub const MODULUS: u128 = 170_141_183_460_469_231_731_687_303_715_884_105_727;

    /// Builds a field element from an integer reduced modulo `p`.
    pub fn from_canonical_u128(raw: u128) -> Self {
        Self(Mersenne127::new(raw))
    }

    /// Returns the canonical integer representative.
    pub fn raw(self) -> u128 {
        self.0.canonical()
    }

    /// Returns the BaseFold `zeta`, which is `-1 mod p` for the prime path.
    pub fn foldable_zeta() -> Self {
        Self(Mersenne127::NEG_ONE)
    }
}

impl From<Mersenne127> for Mersenne127Field {
    fn from(value: Mersenne127) -> Self {
        Self(value)
    }
}

impl From<Mersenne127Field> for Mersenne127 {
    fn from(value: Mersenne127Field) -> Self {
        value.0
    }
}

impl Debug for Mersenne127Field {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_tuple("Mersenne127Field")
            .field(&self.raw())
            .finish()
    }
}

impl From<u64> for Mersenne127Field {
    fn from(value: u64) -> Self {
        Self::from_canonical_u128(u128::from(value))
    }
}

impl From<u128> for Mersenne127Field {
    fn from(value: u128) -> Self {
        Self::from_canonical_u128(value)
    }
}

impl Add for Mersenne127Field {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

impl Sub for Mersenne127Field {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0 - rhs.0)
    }
}

impl Neg for Mersenne127Field {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self(-self.0)
    }
}

impl Mul for Mersenne127Field {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self(self.0 * rhs.0)
    }
}

impl BfRingElement for Mersenne127Field {
    fn zero() -> Self {
        Self(Mersenne127::ZERO)
    }

    fn one() -> Self {
        Self(Mersenne127::ONE)
    }

    fn is_zero(self) -> bool {
        self.0.is_zero()
    }

    fn inverse_unit(self) -> Option<Self> {
        self.0.try_inverse().map(Self)
    }
}

impl BfEncodedElement for Mersenne127Field {
    const FIXED_MERKLE_WIDTH: usize = 16;

    fn transcript_coefficients(self) -> Vec<Vec<u8>> {
        vec![self.ark_canonical_bytes()]
    }

    fn fixed_merkle_bytes(self) -> Vec<u8> {
        self.ark_canonical_bytes()
    }

    fn append_fixed_merkle_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.raw().to_le_bytes());
    }
}

impl BfFieldElement for Mersenne127Field {}

impl ArkCanonicalBytes for Mersenne127Field {
    fn ark_canonical_bytes(&self) -> Vec<u8> {
        // Preserve upstream Ark's canonical little-endian representation.
        let mut bytes = Vec::with_capacity(Self::FIXED_MERKLE_WIDTH);
        self.append_fixed_merkle_bytes(&mut bytes);
        bytes
    }
}

impl BfPrimeField for Mersenne127Field {
    const MODULUS_BITS: usize = 127;

    fn foldable_zeta() -> Self {
        Self::foldable_zeta()
    }
}
