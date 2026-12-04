use p3_field::Field;

use crate::fields::{Sample, read_u64};

pub const VERSION: &[u8] = b"gust/pcs/v2";

/// Full-prefix transcript. The hasher state is a streaming representation of
/// the complete prefix, not a digest that replaces earlier transcript bytes.
pub struct Transcript(blake3::Hasher);

impl Default for Transcript {
    fn default() -> Self {
        Self::new()
    }
}

impl Transcript {
    pub fn new() -> Self {
        Self::domain("Gust full-prefix opening transcript v2")
    }

    pub(crate) fn domain(domain: &str) -> Self {
        Self(blake3::Hasher::new_derive_key(domain))
    }

    fn header(&mut self, tag: &[u8], len: usize) {
        self.0.update(&(tag.len() as u64).to_le_bytes());
        self.0.update(tag);
        self.0.update(&(len as u64).to_le_bytes());
    }

    pub(crate) fn bytes(&mut self, tag: &[u8], data: &[u8]) {
        self.header(tag, data.len());
        self.0.update(data);
    }

    pub(crate) fn number(&mut self, tag: &[u8], number: usize) {
        self.bytes(tag, &(number as u64).to_le_bytes());
    }

    pub(crate) fn scalars<F: Field>(&mut self, tag: &[u8], values: &[F]) {
        self.header(tag, values.len() * F::NUM_BYTES);
        let mut buffer = [0u8; 1024];
        let mut used = 0;
        for &value in values {
            for b in value.into_bytes() {
                buffer[used] = b;
                used += 1;
                if used == buffer.len() {
                    self.0.update(&buffer);
                    used = 0;
                }
            }
        }
        self.0.update(&buffer[..used]);
    }

    // Each request is a separate XOF at the full prior prefix. The request
    // shape is echoed into the prefix before recording its accepted values.
    fn request(&mut self, tag: &[u8], vectors: usize, width: usize) -> blake3::OutputReader {
        self.bytes(b"challenge-type", tag);
        self.number(b"challenge-vector-count", vectors);
        self.number(b"challenge-vector-width-or-range", width);
        let mut fork = Self(self.0.clone());
        fork.bytes(b"xof", b"challenge-random-tape");
        fork.0.finalize_xof()
    }

    pub(crate) fn points<E: Sample>(
        &mut self,
        tag: &[u8],
        count: usize,
        dimension: usize,
    ) -> Vec<Vec<E>> {
        let mut tape = self.request(tag, count, dimension);
        (0..count)
            .map(|_| {
                let point: Vec<_> = (0..dimension).map(|_| E::sample(&mut tape)).collect();
                self.scalars(b"challenge-point", &point);
                point
            })
            .collect()
    }

    pub(crate) fn vector<E: Sample>(&mut self, tag: &[u8], width: usize) -> Vec<E> {
        let mut tape = self.request(tag, 1, width);
        let values: Vec<_> = (0..width).map(|_| E::sample(&mut tape)).collect();
        self.scalars(b"challenge-field-vector", &values);
        values
    }

    pub(crate) fn addresses(&mut self, tag: &[u8], height: usize, count: usize) -> Vec<usize> {
        assert!(height.is_power_of_two());
        let mut tape = self.request(tag, count, height);
        self.header(b"challenge-addresses", count * 8);
        (0..count)
            .map(|_| {
                let x = read_u64(&mut tape) & (height as u64 - 1);
                self.0.update(&x.to_le_bytes());
                x as usize
            })
            .collect()
    }

    pub fn digest(&self) -> [u8; 32] {
        *self.0.finalize().as_bytes()
    }
}
