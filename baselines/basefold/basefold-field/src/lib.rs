//! Finite-field and Galois-ring arithmetic and serialization boundaries for the Rust BaseFold port.

mod backend {
    #[cfg(test)]
    pub(crate) mod ark;
    #[cfg(feature = "non-prime")]
    pub(crate) mod hekate;
}

#[cfg(feature = "non-prime")]
pub mod binary;
pub mod contexts;
pub mod encoding;
pub mod extensions;
#[cfg(feature = "non-prime")]
pub mod galois_ring;
pub mod prime;
#[cfg(feature = "reference-gr-feanor")]
pub mod reference_gr;
pub mod traits;

#[cfg(feature = "non-prime")]
pub use binary::{BinaryTowerField128, BinaryTowerField64};
pub use contexts::{BfContext, GoldilocksCubicContext, Mersenne127QuadraticContext};
#[cfg(feature = "non-prime")]
pub use contexts::{
    Binary128QuadraticContext, Binary64QuarticContext, GaloisRingBinary128QuadraticContext,
    GaloisRingBinary162BaseContext, GaloisRingBinary64CubicContext,
};
#[cfg(feature = "non-prime")]
pub use extensions::{
    BinaryTower128QuadraticExtension, BinaryTower64QuarticExtension,
    GaloisRingBinary128QuadraticExtension, GaloisRingBinary64CubicExtension,
};
pub use extensions::{GoldilocksCubicExtension, Mersenne127QuadraticExtension};
#[cfg(feature = "non-prime")]
pub use galois_ring::{
    GaloisRing2k, GaloisRing2kBinary128, GaloisRing2kBinary162, GaloisRing2kBinary64,
};
pub use prime::{GoldilocksField, Mersenne127Field};

/// Reports the current implementation milestone for this crate.
pub fn status() -> &'static str {
    "finite-field-and-galois-ring-arithmetic-ready"
}
