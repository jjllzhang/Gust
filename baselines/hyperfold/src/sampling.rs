//! Rejection sampling, not modular reduction. Setup seeds are public reproducibility
//! inputs; substituting a seeded XOF for ideal Setup coins is outside the IOP certificate.
use crate::field_m127::{Mersenne127, P};
use p3_dft::{Radix2DitParallel, TwoAdicSubgroupDft};
use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing, PrimeField64};
use p3_goldilocks::Goldilocks;
use p3_matrix::{
    Matrix,
    dense::{RowMajorMatrix, RowMajorMatrixView},
};
use std::sync::OnceLock;

pub trait SampleBase: Field {
    const KIND: crate::params::BaseFieldKind;
    fn fft_root(_log: usize) -> Option<Self> {
        None
    }
    fn sample(reader: &mut blake3::OutputReader) -> Self;

    // Only the Goldilocks RS map uses the subgroup FFT. QA and the M127
    // evaluation-message RS encoder retain their native paths.
    fn rs_encode_blocks<T: Field + BasedVectorSpace<Self>>(
        _message: &[T],
        _k0: usize,
        _n0: usize,
    ) -> Option<Vec<T>> {
        None
    }
}
impl SampleBase for Goldilocks {
    fn fft_root(log: usize) -> Option<Self> {
        use p3_field::TwoAdicField;
        (log <= 32).then(|| Self::two_adic_generator(log))
    }
    const KIND: crate::params::BaseFieldKind = crate::params::BaseFieldKind::Goldilocks;

    fn rs_encode_blocks<T: Field + BasedVectorSpace<Self>>(
        message: &[T],
        k0: usize,
        n0: usize,
    ) -> Option<Vec<T>> {
        static FFT: OnceLock<Radix2DitParallel<Goldilocks>> = OnceLock::new();
        let coefficients = RowMajorMatrixView::new(message, k0).transpose_packable();
        let width = coefficients.width;
        let base_width = width * T::DIMENSION;
        let mut scalars = T::flatten_to_base(coefficients.values);
        scalars.resize(n0 * base_width, Self::ZERO);
        let evaluations = FFT
            .get_or_init(Radix2DitParallel::default)
            .dft_batch(RowMajorMatrix::new(scalars, base_width))
            .to_row_major_matrix();
        let values = T::reconstitute_from_base(evaluations.values);
        Some(
            RowMajorMatrix::new(values, width)
                .transpose_packable()
                .values,
        )
    }

    fn sample(reader: &mut blake3::OutputReader) -> Self {
        loop {
            let mut b = [0; 8];
            reader.fill(&mut b);
            let x = u64::from_le_bytes(b);
            if x < Self::ORDER_U64 {
                return Self::from_u64(x);
            }
        }
    }
}
impl SampleBase for Mersenne127 {
    const KIND: crate::params::BaseFieldKind = crate::params::BaseFieldKind::M127;
    fn sample(reader: &mut blake3::OutputReader) -> Self {
        loop {
            let mut b = [0; 16];
            reader.fill(&mut b);
            let x = u128::from_le_bytes(b) & P;
            if x < P {
                return Self::new(x);
            }
        }
    }
}
pub fn stream(seed: &[u8; 32], role: &[u8], index: u64) -> blake3::OutputReader {
    let mut h = blake3::Hasher::new();
    h.update(b"hyperfold-setup-v1");
    h.update(seed);
    h.update(&(role.len() as u64).to_le_bytes());
    h.update(role);
    h.update(&index.to_le_bytes());
    h.finalize_xof()
}
pub fn nonzero<F: SampleBase>(r: &mut blake3::OutputReader) -> F {
    loop {
        let x = F::sample(r);
        if !x.is_zero() {
            return x;
        }
    }
}
