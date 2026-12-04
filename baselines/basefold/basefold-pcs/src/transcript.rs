//! Hash transcript for BaseFold PCS.
//!
//! Migrated prime-field paths source their bytes from ark canonical
//! serialization. Hekate-backed binary-field paths and Galois-ring paths
//! likewise centralize their byte layout behind the field crate's `BfElement`
//! adapters.

use basefold_field::traits::BfElement;
#[cfg(feature = "non-prime")]
use basefold_field::{
    galois_ring::GaloisRing2kConfig, BinaryTowerField128, BinaryTowerField64, GaloisRing2k,
};
use basefold_field::{GoldilocksField, Mersenne127Field};

/// Transcript digest width in bytes.
pub const DIGEST_BYTES: usize = 32;

/// Domain-separation tag for transcript initialization.
pub const INIT_TAG: u8 = 0x42;

/// Domain-separation tag for absorbing raw bytes.
pub const ABSORB_BYTES_TAG: u8 = 0x01;

/// Domain-separation tag for absorbing field elements.
pub const ABSORB_FIELD_TAG: u8 = 0x02;

/// Domain-separation tag for initializing a challenge stream.
pub const CHALLENGE_STREAM_INIT_TAG: u8 = 0x20;

/// Domain-separation tag for challenge-stream counter blocks.
pub const CHALLENGE_STREAM_COUNTER_TAG: u8 = 0x21;

/// Prefix used by field-element challenges.
pub const FIELD_CHALLENGE_LABEL_PREFIX: &str = "fe/";

/// Prefix used by index challenges.
pub const INDEX_CHALLENGE_LABEL_PREFIX: &str = "idx/";

/// Transcript byte-order configuration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TranscriptByteOrder {
    #[default]
    BigEndian,
    LittleEndian,
}

/// Runtime transcript configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashTranscriptConfig {
    pub domain_separator: String,
    pub byte_order: TranscriptByteOrder,
    pub error_prefix: String,
}

impl HashTranscriptConfig {
    /// Builds a config with the provided domain separator and default settings.
    pub fn new(domain_separator: impl Into<String>) -> Self {
        Self {
            domain_separator: domain_separator.into(),
            ..Self::default()
        }
    }
}

impl Default for HashTranscriptConfig {
    fn default() -> Self {
        Self {
            domain_separator: "BaseFoldPCS/v1".to_owned(),
            byte_order: TranscriptByteOrder::BigEndian,
            error_prefix: "HashTranscript".to_owned(),
        }
    }
}

/// Errors returned by transcript challenge helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranscriptError {
    InvalidUpperBound { error_prefix: String },
    UnsupportedRange { error_prefix: String },
}

impl core::fmt::Display for TranscriptError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidUpperBound { error_prefix } => {
                write!(
                    formatter,
                    "{error_prefix}::ChallengeIndex: upper_bound must be positive"
                )
            }
            Self::UnsupportedRange { error_prefix } => {
                write!(
                    formatter,
                    "{error_prefix}::ChallengeIndex: unsupported range"
                )
            }
        }
    }
}

impl std::error::Error for TranscriptError {}

/// Hash-based Fiat-Shamir transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashTranscript {
    config: HashTranscriptConfig,
    state: [u8; DIGEST_BYTES],
}

impl HashTranscript {
    /// Builds a transcript with the requested configuration.
    pub fn new(config: HashTranscriptConfig) -> Self {
        let state = tagged_hash(
            INIT_TAG,
            &[],
            config.domain_separator.as_bytes(),
            config.byte_order,
        );
        Self { config, state }
    }

    /// Returns the current digest state.
    pub const fn state(&self) -> [u8; DIGEST_BYTES] {
        self.state
    }

    /// Absorbs raw bytes under tag `0x01`.
    pub fn absorb_bytes(&mut self, bytes: &[u8]) {
        self.state = tagged_hash(ABSORB_BYTES_TAG, &self.state, bytes, self.config.byte_order);
    }

    /// Absorbs a digest by forwarding to `absorb_bytes`.
    pub fn absorb_digest(&mut self, digest: [u8; DIGEST_BYTES]) {
        self.absorb_bytes(&digest);
    }

    /// Absorbs a base-field element under tag `0x02`.
    pub fn absorb_field_element<F: BfElement>(&mut self, value: F) {
        let payload = serialize_field_element(value, self.config.byte_order);
        self.state = tagged_hash(
            ABSORB_FIELD_TAG,
            &self.state,
            &payload,
            self.config.byte_order,
        );
    }

    /// Samples a base-field challenge using the `fe/<label>` stream.
    pub fn challenge_field_element<F: TranscriptFieldElement>(&self, label: &str) -> F {
        let mut stream = ChallengeStream::new(
            &self.config,
            self.state,
            &format!("{FIELD_CHALLENGE_LABEL_PREFIX}{label}"),
        );
        F::sample_from_challenge_bytes(&mut || stream.read_byte())
    }

    /// Samples an index challenge using the `idx/<label>` stream.
    pub fn challenge_index(
        &self,
        label: &str,
        upper_bound: usize,
    ) -> Result<usize, TranscriptError> {
        if upper_bound == 0 {
            return Err(TranscriptError::InvalidUpperBound {
                error_prefix: self.config.error_prefix.clone(),
            });
        }
        if upper_bound == 1 {
            return Ok(0);
        }

        let mut stream = ChallengeStream::new(
            &self.config,
            self.state,
            &format!("{INDEX_CHALLENGE_LABEL_PREFIX}{label}"),
        );
        stream.sample_index(upper_bound)
    }
}

/// Serializes one field element from the field crate's transcript coefficients.
pub fn serialize_field_element<F: BfElement>(value: F, byte_order: TranscriptByteOrder) -> Vec<u8> {
    let coefficients = value.transcript_coefficients();
    let mut out = Vec::new();
    append_u64(&mut out, coefficients.len() as u64, byte_order);
    for coefficient in coefficients {
        append_u64(&mut out, coefficient.len() as u64, byte_order);
        out.extend_from_slice(&coefficient);
    }
    out
}

/// Base-field types that can be sampled from the transcript challenge stream.
pub trait TranscriptFieldElement: BfElement {
    fn sample_from_challenge_bytes(next_byte: &mut dyn FnMut() -> u8) -> Self;
}

#[cfg(feature = "non-prime")]
impl TranscriptFieldElement for BinaryTowerField64 {
    fn sample_from_challenge_bytes(next_byte: &mut dyn FnMut() -> u8) -> Self {
        let mut raw = 0_u64;
        for bit_index in 0..64 {
            if next_byte() & 1 != 0 {
                raw |= 1_u64 << bit_index;
            }
        }
        Self::from_raw(raw)
    }
}

#[cfg(feature = "non-prime")]
impl TranscriptFieldElement for BinaryTowerField128 {
    fn sample_from_challenge_bytes(next_byte: &mut dyn FnMut() -> u8) -> Self {
        let mut raw = 0_u128;
        for bit_index in 0..128 {
            if next_byte() & 1 != 0 {
                raw |= 1_u128 << bit_index;
            }
        }
        Self::from_raw(raw)
    }
}

impl TranscriptFieldElement for GoldilocksField {
    fn sample_from_challenge_bytes(next_byte: &mut dyn FnMut() -> u8) -> Self {
        Self::from_canonical_u64(sample_u64_less_than(next_byte, Self::MODULUS))
    }
}

impl TranscriptFieldElement for Mersenne127Field {
    fn sample_from_challenge_bytes(next_byte: &mut dyn FnMut() -> u8) -> Self {
        Self::from_canonical_u128(sample_u128_less_than(next_byte, Self::MODULUS))
    }
}

#[cfg(feature = "non-prime")]
impl<Config, const K: u32, const R: usize> TranscriptFieldElement for GaloisRing2k<Config, K, R>
where
    Config: GaloisRing2kConfig + Send + Sync,
{
    fn sample_from_challenge_bytes(next_byte: &mut dyn FnMut() -> u8) -> Self {
        let modulus = two_power_modulus(K);
        let mut coefficients = [0; R];
        for coefficient in &mut coefficients {
            *coefficient = sample_u64_less_than(next_byte, modulus);
        }
        Self::from_coefficients(coefficients)
    }
}

fn tagged_hash(
    tag: u8,
    state: &[u8],
    payload: &[u8],
    byte_order: TranscriptByteOrder,
) -> [u8; DIGEST_BYTES] {
    let mut input = Vec::with_capacity(1 + state.len() + 8 + payload.len());
    input.push(tag);
    input.extend_from_slice(state);
    append_u64(&mut input, payload.len() as u64, byte_order);
    input.extend_from_slice(payload);
    *blake3::hash(&input).as_bytes()
}

fn append_u64(out: &mut Vec<u8>, value: u64, byte_order: TranscriptByteOrder) {
    match byte_order {
        TranscriptByteOrder::BigEndian => out.extend_from_slice(&value.to_be_bytes()),
        TranscriptByteOrder::LittleEndian => out.extend_from_slice(&value.to_le_bytes()),
    }
}

#[cfg(feature = "non-prime")]
fn two_power_modulus(k: u32) -> u64 {
    assert!(
        (1..63).contains(&k),
        "GaloisRing2k transcript sampling supports 1 <= k < 63"
    );
    1_u64 << k
}

#[derive(Debug, Clone)]
struct ChallengeStream {
    config: HashTranscriptConfig,
    digest_state: [u8; DIGEST_BYTES],
    counter: u64,
    buf: [u8; DIGEST_BYTES],
    offset: usize,
}

impl ChallengeStream {
    fn new(config: &HashTranscriptConfig, state: [u8; DIGEST_BYTES], label: &str) -> Self {
        let digest_state = tagged_hash(
            CHALLENGE_STREAM_INIT_TAG,
            &state,
            label.as_bytes(),
            config.byte_order,
        );
        Self {
            config: config.clone(),
            digest_state,
            counter: 0,
            buf: [0; DIGEST_BYTES],
            offset: DIGEST_BYTES,
        }
    }

    fn sample_index(&mut self, upper_bound: usize) -> Result<usize, TranscriptError> {
        if upper_bound == 0 {
            return Err(TranscriptError::InvalidUpperBound {
                error_prefix: self.config.error_prefix.clone(),
            });
        }
        if upper_bound == 1 {
            return Ok(0);
        }

        let upper_bound_u64 =
            u64::try_from(upper_bound).map_err(|_| TranscriptError::UnsupportedRange {
                error_prefix: self.config.error_prefix.clone(),
            })?;
        if upper_bound_u64 > i64::MAX as u64 {
            return Err(TranscriptError::UnsupportedRange {
                error_prefix: self.config.error_prefix.clone(),
            });
        }
        let bits = u64::BITS as usize - (upper_bound_u64 - 1).leading_zeros() as usize;
        if bits == 0 || bits > 63 {
            return Err(TranscriptError::UnsupportedRange {
                error_prefix: self.config.error_prefix.clone(),
            });
        }
        let byte_len = bits.div_ceil(8);
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1_u64 << bits) - 1
        };

        loop {
            let mut bytes = vec![0_u8; byte_len];
            self.read_bytes(&mut bytes);
            let mut candidate = 0_u64;
            for byte in bytes {
                candidate = (candidate << 8) | u64::from(byte);
            }
            candidate &= mask;
            if candidate < upper_bound_u64 {
                return Ok(candidate as usize);
            }
        }
    }

    fn read_bytes(&mut self, out: &mut [u8]) {
        let mut written = 0_usize;
        while written < out.len() {
            if self.offset == DIGEST_BYTES {
                self.buf = self.digest_block(self.counter);
                self.counter += 1;
                self.offset = 0;
            }
            let take = (out.len() - written).min(DIGEST_BYTES - self.offset);
            out[written..written + take]
                .copy_from_slice(&self.buf[self.offset..self.offset + take]);
            self.offset += take;
            written += take;
        }
    }

    fn read_byte(&mut self) -> u8 {
        let mut out = [0_u8; 1];
        self.read_bytes(&mut out);
        out[0]
    }

    fn digest_block(&self, counter: u64) -> [u8; DIGEST_BYTES] {
        let mut payload = Vec::with_capacity(8);
        append_u64(&mut payload, counter, self.config.byte_order);
        tagged_hash(
            CHALLENGE_STREAM_COUNTER_TAG,
            &self.digest_state,
            &payload,
            self.config.byte_order,
        )
    }
}

fn sample_u64_less_than(next_byte: &mut dyn FnMut() -> u8, upper_bound: u64) -> u64 {
    if upper_bound <= 1 {
        return 0;
    }
    let bits = u64::BITS as usize - (upper_bound - 1).leading_zeros() as usize;
    let byte_len = bits.div_ceil(8);
    let mask = if bits == u64::BITS as usize {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    };
    loop {
        let mut candidate = 0_u64;
        for byte_index in 0..byte_len {
            candidate |= u64::from(next_byte()) << (8 * byte_index);
        }
        candidate &= mask;
        if candidate < upper_bound {
            return candidate;
        }
    }
}

fn sample_u128_less_than(next_byte: &mut dyn FnMut() -> u8, upper_bound: u128) -> u128 {
    if upper_bound <= 1 {
        return 0;
    }
    let bits = u128::BITS as usize - (upper_bound - 1).leading_zeros() as usize;
    let byte_len = bits.div_ceil(8);
    let mask = if bits == u128::BITS as usize {
        u128::MAX
    } else {
        (1_u128 << bits) - 1
    };
    loop {
        let mut candidate = 0_u128;
        for byte_index in 0..byte_len {
            candidate |= u128::from(next_byte()) << (8 * byte_index);
        }
        candidate &= mask;
        if candidate < upper_bound {
            return candidate;
        }
    }
}
