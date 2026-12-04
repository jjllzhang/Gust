//! Typed BaseFold field and challenge-extension pairings.

use crate::traits::BfElement;
#[cfg(feature = "non-prime")]
use crate::{
    BinaryTower128QuadraticExtension, BinaryTower64QuarticExtension, BinaryTowerField128,
    BinaryTowerField64, GaloisRing2kBinary128, GaloisRing2kBinary162, GaloisRing2kBinary64,
    GaloisRingBinary128QuadraticExtension, GaloisRingBinary64CubicExtension,
};
use crate::{
    GoldilocksCubicExtension, GoldilocksField, Mersenne127Field, Mersenne127QuadraticExtension,
};

/// Static pairing of a BaseFold base target and its challenge extension.
pub trait BfContext {
    /// Base arithmetic target used by the code and PCS layers.
    type Base: BfElement;

    /// Challenge-extension target used by the PCS opening path.
    type Extension: BfElement;

    /// Stable release context id.
    const CONTEXT_ID: &'static str;

    /// Human-readable context label used in benchmark CSVs.
    const CONTEXT_LABEL: &'static str;

    /// Returns the BaseFold `zeta` used by the default `G0` construction.
    fn basefold_zeta() -> Self::Base;
}

/// Goldilocks base field with the native cubic extension.
pub enum GoldilocksCubicContext {}

impl BfContext for GoldilocksCubicContext {
    type Base = GoldilocksField;
    type Extension = GoldilocksCubicExtension;

    const CONTEXT_ID: &'static str = "field-prime64-ext";
    const CONTEXT_LABEL: &'static str = "Goldilocks + cubic extension";

    fn basefold_zeta() -> Self::Base {
        GoldilocksField::foldable_zeta()
    }
}

/// Mersenne127 base field with the native quadratic extension.
pub enum Mersenne127QuadraticContext {}

impl BfContext for Mersenne127QuadraticContext {
    type Base = Mersenne127Field;
    type Extension = Mersenne127QuadraticExtension;

    const CONTEXT_ID: &'static str = "field-prime128-ext";
    const CONTEXT_LABEL: &'static str = "Mersenne127 + quadratic extension";

    fn basefold_zeta() -> Self::Base {
        Mersenne127Field::foldable_zeta()
    }
}

/// Hekate binary tower base field with its quartic challenge extension.
#[cfg(feature = "non-prime")]
pub enum Binary64QuarticContext {}

#[cfg(feature = "non-prime")]
impl BfContext for Binary64QuarticContext {
    type Base = BinaryTowerField64;
    type Extension = BinaryTower64QuarticExtension;

    const CONTEXT_ID: &'static str = "field-f2p64-ext";
    const CONTEXT_LABEL: &'static str = "binary tower 64 + quartic extension";

    fn basefold_zeta() -> Self::Base {
        BinaryTowerField64::generator()
    }
}

/// Hekate binary tower base field with its quadratic challenge extension.
#[cfg(feature = "non-prime")]
pub enum Binary128QuadraticContext {}

#[cfg(feature = "non-prime")]
impl BfContext for Binary128QuadraticContext {
    type Base = BinaryTowerField128;
    type Extension = BinaryTower128QuadraticExtension;

    const CONTEXT_ID: &'static str = "field-f2p128-ext";
    const CONTEXT_LABEL: &'static str = "binary tower 128 + quadratic extension";

    fn basefold_zeta() -> Self::Base {
        BinaryTowerField128::generator()
    }
}

/// `GR(2^K, 64)` context with its cubic challenge extension.
#[cfg(feature = "non-prime")]
pub struct GaloisRingBinary64CubicContext<const K: u32>;

#[cfg(feature = "non-prime")]
impl<const K: u32> BfContext for GaloisRingBinary64CubicContext<K> {
    type Base = GaloisRing2kBinary64<K>;
    type Extension = GaloisRingBinary64CubicExtension<K>;

    const CONTEXT_ID: &'static str = match K {
        16 => "ring-gr-2p16-64-ext",
        32 => "ring-gr-2p32-64-ext",
        _ => "ring-gr-2pk-64-ext",
    };
    const CONTEXT_LABEL: &'static str = match K {
        16 => "GR(2^16,64) + cubic extension",
        32 => "GR(2^32,64) + cubic extension",
        _ => "GR(2^K,64) + cubic extension",
    };

    fn basefold_zeta() -> Self::Base {
        GaloisRing2kBinary64::<K>::generator()
    }
}

/// `GR(2^K, 128)` context with its quadratic challenge extension.
#[cfg(feature = "non-prime")]
pub struct GaloisRingBinary128QuadraticContext<const K: u32>;

#[cfg(feature = "non-prime")]
impl<const K: u32> BfContext for GaloisRingBinary128QuadraticContext<K> {
    type Base = GaloisRing2kBinary128<K>;
    type Extension = GaloisRingBinary128QuadraticExtension<K>;

    const CONTEXT_ID: &'static str = match K {
        16 => "ring-gr-2p16-128-ext",
        32 => "ring-gr-2p32-128-ext",
        _ => "ring-gr-2pk-128-ext",
    };
    const CONTEXT_LABEL: &'static str = match K {
        16 => "GR(2^16,128) + quadratic extension",
        32 => "GR(2^32,128) + quadratic extension",
        _ => "GR(2^K,128) + quadratic extension",
    };

    fn basefold_zeta() -> Self::Base {
        GaloisRing2kBinary128::<K>::generator()
    }
}

/// `GR(2^K, 162)` context using base-ring PCS challenges.
#[cfg(feature = "non-prime")]
pub struct GaloisRingBinary162BaseContext<const K: u32>;

#[cfg(feature = "non-prime")]
impl<const K: u32> BfContext for GaloisRingBinary162BaseContext<K> {
    type Base = GaloisRing2kBinary162<K>;
    type Extension = GaloisRing2kBinary162<K>;

    const CONTEXT_ID: &'static str = match K {
        16 => "ring-gr-2p16-162",
        _ => "ring-gr-2pk-162",
    };
    const CONTEXT_LABEL: &'static str = match K {
        16 => "GR(2^16;162)",
        _ => "GR(2^K;162)",
    };

    fn basefold_zeta() -> Self::Base {
        GaloisRing2kBinary162::<K>::generator()
    }
}
