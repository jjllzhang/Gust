//! Shared algebra and encoding traits for the Rust BaseFold field layer.

use core::fmt::Debug;
use core::ops::{Add, Mul, Neg, Sub};

/// Minimal arithmetic contract shared by all current BaseFold arithmetic targets.
///
/// This trait intentionally uses ring terminology because `GR(2^K, R)` targets
/// are rings with zero divisors when `K > 1`.
pub trait BfRingElement:
    Copy
    + Clone
    + Debug
    + Default
    + Eq
    + PartialEq
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
{
    /// Additive identity.
    fn zero() -> Self;

    /// Multiplicative identity.
    fn one() -> Self;

    /// Returns `true` when the element is zero.
    fn is_zero(self) -> bool;

    /// Returns `true` when the element is multiplicatively invertible.
    ///
    /// Field implementations use the default `nonzero` predicate. Ring
    /// implementations must override this when nonzero zero divisors exist.
    fn is_unit(self) -> bool {
        !self.is_zero()
    }

    /// Squares the element.
    fn square(self) -> Self {
        self * self
    }

    /// Inverts the element when it is a unit.
    fn inverse_unit(self) -> Option<Self>;
}

/// Protocol encoding contract shared by BaseFold arithmetic targets.
pub trait BfEncodedElement: Copy {
    /// Fixed-width Merkle encoding width in bytes.
    const FIXED_MERKLE_WIDTH: usize;

    /// Returns the per-coefficient byte slices used by transcript encoding.
    fn transcript_coefficients(self) -> Vec<Vec<u8>>;

    /// Returns the fixed-width bytes used by Merkle hashing.
    fn fixed_merkle_bytes(self) -> Vec<u8>;

    /// Appends the same bytes to a caller-owned Merkle scratch buffer.
    fn append_fixed_merkle_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.fixed_merkle_bytes());
    }
}

/// Complete BaseFold element contract used by PCS, code, compiler, and bench crates.
pub trait BfElement: BfRingElement + BfEncodedElement {}

impl<T> BfElement for T where T: BfRingElement + BfEncodedElement {}

/// Marker for targets that are true finite fields.
pub trait BfFieldElement: BfElement {}

/// Binary field contract for characteristic-2 field targets.
pub trait BfBinaryField: BfFieldElement {
    /// Total extension degree over `F_2`.
    const DEGREE_OVER_F2: usize;
}

/// Prime base-field contract for the `field-prime*` path.
pub trait BfPrimeField: BfFieldElement {
    /// Bit length of the underlying prime modulus.
    const MODULUS_BITS: usize;

    /// Returns the `zeta` used by the BaseFold `G0 = [1, zeta, 1, 1]` path.
    ///
    /// Release prime-field contexts use `zeta = -1 mod p`.
    fn foldable_zeta() -> Self;
}

/// Inverts a non-zero binary field element via `a^(2^m - 2)`.
pub fn inverse_by_binary_degree<F: BfBinaryField>(value: F) -> Option<F> {
    if value.is_zero() {
        return None;
    }

    let base = value;
    let mut acc = base;
    let steps = F::DEGREE_OVER_F2
        .checked_sub(2)
        .expect("binary field degree must be at least 2");
    for _ in 0..steps {
        acc = acc.square() * base;
    }
    Some(acc.square())
}
