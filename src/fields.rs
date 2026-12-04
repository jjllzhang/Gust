use p3_field::extension::BinomialExtensionField;
use p3_field::{BasedVectorSpace, Field};

pub use p3_binary_field::{BinaryField64, BinaryField128};

pub use crate::fp64::{Fp64, Fp64Quad};
pub use crate::m127::Mersenne127;
pub use p3_goldilocks::Goldilocks;

pub type GoldExt2 = BinomialExtensionField<Goldilocks, 2>;
pub const GOLD_MODULUS: u64 = 0xffff_ffff_0000_0001;

/// Sampling from the entire field, including zero.
pub trait Sample: Field {
    /// Stable domain identifier for canonical element encodings.
    const DOMAIN: &'static [u8];

    fn sample(tape: &mut blake3::OutputReader) -> Self;

    /// Decode the unframed fixed-width scalar at the commitment boundary.
    fn from_commitment_bytes(bytes: &[u8]) -> Option<Self> {
        let (value, rest) = postcard::take_from_bytes::<Self>(bytes).ok()?;
        (rest.is_empty() && value.into_bytes().into_iter().eq(bytes.iter().copied()))
            .then_some(value)
    }

    /// Binary tower serde uses integers; the PCS wire uses fixed-width bytes.
    const FIXED_BINARY_WIRE: bool = false;
}

macro_rules! binary_sample {
    ($field:ty, $domain:literal, $bytes:literal) => {
        impl Sample for $field {
            const DOMAIN: &'static [u8] = $domain;
            const FIXED_BINARY_WIRE: bool = true;

            fn sample(tape: &mut blake3::OutputReader) -> Self {
                let mut bytes = [0; $bytes];
                tape.fill(&mut bytes);
                Self::from_le_bytes(bytes)
            }

            fn from_commitment_bytes(bytes: &[u8]) -> Option<Self> {
                Some(Self::from_le_bytes(bytes.try_into().ok()?))
            }
        }
    };
}

binary_sample!(BinaryField64, b"binary64/p3-tower-le", 8);
binary_sample!(BinaryField128, b"binary128/p3-tower-le", 16);

/// Sample from the multiplicative group (for HFC diagonals, not sparse parity).
pub(crate) fn sample_nonzero<F: Sample>(tape: &mut blake3::OutputReader) -> F {
    loop {
        let x = F::sample(tape);
        if !x.is_zero() {
            return x;
        }
    }
}

impl Sample for Goldilocks {
    const DOMAIN: &'static [u8] = b"goldilocks";

    fn sample(tape: &mut blake3::OutputReader) -> Self {
        Self::new(reject_u64(tape, GOLD_MODULUS))
    }
}

impl Sample for Fp64 {
    const DOMAIN: &'static [u8] = b"fp64";

    fn sample(tape: &mut blake3::OutputReader) -> Self {
        Self::new(reject_u64(tape, crate::fp64::P))
    }
}

impl Sample for Mersenne127 {
    const DOMAIN: &'static [u8] = b"m127";

    fn sample(tape: &mut blake3::OutputReader) -> Self {
        loop {
            let mut bytes = [0; 16];
            tape.fill(&mut bytes);
            let n = u128::from_le_bytes(bytes) & crate::m127::P;
            if n < crate::m127::P {
                return Self::new(n);
            }
        }
    }
}

impl Sample for GoldExt2 {
    const DOMAIN: &'static [u8] = b"goldilocks/x^2-7";

    fn sample(tape: &mut blake3::OutputReader) -> Self {
        Self::from_basis_coefficients_fn(|_| Goldilocks::sample(tape))
    }
}

impl Sample for Fp64Quad {
    const DOMAIN: &'static [u8] = b"fp64/x^2-2";

    fn sample(tape: &mut blake3::OutputReader) -> Self {
        Self::from_basis_coefficients_fn(|_| Fp64::sample(tape))
    }
}

pub(crate) fn read_u64(tape: &mut blake3::OutputReader) -> u64 {
    let mut bytes = [0; 8];
    tape.fill(&mut bytes);
    u64::from_le_bytes(bytes)
}

fn reject_u64(tape: &mut blake3::OutputReader, modulus: u64) -> u64 {
    loop {
        let n = read_u64(tape);
        if n < modulus {
            return n;
        }
    }
}

pub(crate) fn setup_tape(
    seed: &[u8; 32],
    tag: &[u8],
    level: usize,
    column: usize,
) -> blake3::OutputReader {
    let mut hasher = blake3::Hasher::new_keyed(seed);
    hasher.update(b"gust/setup/v1");
    hasher.update(&(tag.len() as u64).to_le_bytes());
    hasher.update(tag);
    hasher.update(&(level as u64).to_le_bytes());
    hasher.update(&(column as u64).to_le_bytes());
    hasher.finalize_xof()
}
