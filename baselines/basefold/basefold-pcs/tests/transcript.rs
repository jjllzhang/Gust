use basefold_field::encoding::transcript_bytes;
#[cfg(feature = "non-prime")]
use basefold_field::galois_ring::LEGACY_BINARY128_BETA_TRACE_1;
use basefold_field::traits::{BfElement, BfRingElement};
#[cfg(feature = "non-prime")]
use basefold_field::{
    BinaryTower128QuadraticExtension, BinaryTower64QuarticExtension, BinaryTowerField128,
    BinaryTowerField64, GaloisRing2kBinary128, GaloisRing2kBinary64,
    GaloisRingBinary128QuadraticExtension, GaloisRingBinary64CubicExtension,
};
use basefold_field::{
    GoldilocksCubicExtension, GoldilocksField, Mersenne127Field, Mersenne127QuadraticExtension,
};
use basefold_pcs::challenge::{
    sample_extension_challenge, serialize_extension_element, serialize_extension_polynomial,
    ExtensionChallengeField,
};
use basefold_pcs::transcript::{
    serialize_field_element, HashTranscript, HashTranscriptConfig, TranscriptByteOrder,
    TranscriptFieldElement,
};

const DIGEST_BYTES: usize = 32;

#[test]
fn init_state_should_hash_tag_length_and_domain_separator() {
    let config = HashTranscriptConfig {
        domain_separator: "BaseFoldPCS/v1".to_owned(),
        byte_order: TranscriptByteOrder::BigEndian,
        error_prefix: "BaseFoldHashTranscript".to_owned(),
    };
    let transcript = HashTranscript::new(config.clone());

    let mut expected_input = Vec::new();
    expected_input.push(0x42);
    expected_input.extend_from_slice(&(config.domain_separator.len() as u64).to_be_bytes());
    expected_input.extend_from_slice(config.domain_separator.as_bytes());

    assert_eq!(
        transcript.state(),
        *blake3::hash(&expected_input).as_bytes()
    );
}

#[cfg(feature = "non-prime")]
#[test]
fn absorb_field_element_should_use_variable_width_encoding() {
    let config = HashTranscriptConfig {
        domain_separator: "BaseFoldPCS/v1".to_owned(),
        byte_order: TranscriptByteOrder::BigEndian,
        error_prefix: "BaseFoldHashTranscript".to_owned(),
    };
    let mut transcript = HashTranscript::new(config.clone());
    let value = BinaryTowerField64::from_raw((1_u64 << 0) | (1_u64 << 3) | (1_u64 << 63));

    let init_state = transcript.state();
    transcript.absorb_field_element(value);

    let payload = serialize_field_element(value, TranscriptByteOrder::BigEndian);
    let mut expected_input = Vec::new();
    expected_input.push(0x02);
    expected_input.extend_from_slice(&init_state);
    expected_input.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    expected_input.extend_from_slice(&payload);

    assert_eq!(
        transcript.state(),
        *blake3::hash(&expected_input).as_bytes()
    );
}

#[cfg(feature = "non-prime")]
#[test]
fn challenge_field_element_should_match_manual_stream_sampling() {
    let config = HashTranscriptConfig {
        domain_separator: "BaseFoldPCS/v1".to_owned(),
        byte_order: TranscriptByteOrder::BigEndian,
        error_prefix: "BaseFoldHashTranscript".to_owned(),
    };
    let mut transcript = HashTranscript::new(config.clone());
    transcript.absorb_bytes(b"transcript-case");

    let actual = transcript.challenge_field_element::<BinaryTowerField64>("r/0");
    let expected =
        manual_challenge_field_element::<BinaryTowerField64>(transcript.state(), &config, "r/0");
    assert_eq!(actual.raw(), expected.raw());
}

#[test]
fn prime_challenge_field_element_should_match_manual_stream_sampling() {
    let config = HashTranscriptConfig {
        domain_separator: "BaseFoldPCS/v1".to_owned(),
        byte_order: TranscriptByteOrder::BigEndian,
        error_prefix: "BaseFoldHashTranscript".to_owned(),
    };
    let mut transcript = HashTranscript::new(config.clone());
    transcript.absorb_bytes(b"prime-transcript-case");

    let actual64 = transcript.challenge_field_element::<GoldilocksField>("r/0");
    let expected64 =
        manual_challenge_field_element::<GoldilocksField>(transcript.state(), &config, "r/0");
    assert_eq!(actual64, expected64);

    let actual128 = transcript.challenge_field_element::<Mersenne127Field>("r/1");
    let expected128 =
        manual_challenge_field_element::<Mersenne127Field>(transcript.state(), &config, "r/1");
    assert_eq!(actual128, expected128);
}

#[test]
fn challenge_index_should_match_manual_rejection_sampling() {
    let config = HashTranscriptConfig {
        domain_separator: "BaseFoldPCS/v1".to_owned(),
        byte_order: TranscriptByteOrder::BigEndian,
        error_prefix: "BaseFoldHashTranscript".to_owned(),
    };
    let mut transcript = HashTranscript::new(config.clone());
    transcript.absorb_field_element(Mersenne127Field::from(0xdead_beef_u64));

    let actual = transcript
        .challenge_index("mu/0", 17)
        .expect("upper bound is valid");
    let expected = manual_challenge_index(transcript.state(), &config, "mu/0", 17);
    assert_eq!(actual, expected);
}

#[cfg(feature = "non-prime")]
#[test]
fn gr_extension_modulus_coefficients_should_match_fixed_challenge_contract() {
    assert_gr64_degree3_modulus_shape::<16>("GR(2^16, 64)");
    assert_gr64_degree3_modulus_shape::<32>("GR(2^32, 64)");
    assert_gr128_degree2_modulus_shape::<16>("GR(2^16, 128)");
    assert_gr128_degree2_modulus_shape::<32>("GR(2^32, 128)");
}

#[test]
fn prime_extension_modulus_coefficients_should_match_ark_configs() {
    assert_eq!(
        extension_modulus_coefficients::<GoldilocksField, GoldilocksCubicExtension>(),
        vec![
            -GoldilocksField::from(2_u64),
            GoldilocksField::zero(),
            GoldilocksField::zero(),
            GoldilocksField::one()
        ],
        "Goldilocks cubic extension should use X^3 - 2"
    );
    assert_eq!(
        extension_modulus_coefficients::<Mersenne127Field, Mersenne127QuadraticExtension>(),
        vec![
            Mersenne127Field::one(),
            Mersenne127Field::zero(),
            Mersenne127Field::one()
        ],
        "Mersenne127 quadratic extension should use X^2 + 1"
    );
}

#[cfg(feature = "non-prime")]
#[test]
fn binary_extension_modulus_coefficients_should_match_hekate_towers() {
    assert_eq!(
        extension_modulus_coefficients::<BinaryTowerField64, BinaryTower64QuarticExtension>(),
        BinaryTower64QuarticExtension::tower_modulus_coefficients().to_vec(),
        "Hekate BinaryTowerField64 challenge extension should use the Block256 tower relation"
    );
    assert_eq!(
        extension_modulus_coefficients::<BinaryTowerField128, BinaryTower128QuadraticExtension>(),
        BinaryTower128QuadraticExtension::tower_modulus_coefficients().to_vec(),
        "Hekate BinaryTowerField128 challenge extension should use the Block256 tower relation"
    );
}

#[cfg(feature = "non-prime")]
#[test]
fn gr_extension_polynomial_serialization_should_match_manual_encoding() {
    assert_extension_polynomial_serialization::<
        GaloisRing2kBinary64<16>,
        GaloisRingBinary64CubicExtension<16>,
    >(
        "GR(2^16, 64) degree-3 extension",
        gr64_degree3_modulus_coefficients::<16>(),
    );
    assert_extension_polynomial_serialization::<
        GaloisRing2kBinary64<32>,
        GaloisRingBinary64CubicExtension<32>,
    >(
        "GR(2^32, 64) degree-3 extension",
        gr64_degree3_modulus_coefficients::<32>(),
    );
    assert_extension_polynomial_serialization::<
        GaloisRing2kBinary128<16>,
        GaloisRingBinary128QuadraticExtension<16>,
    >(
        "GR(2^16, 128) degree-2 extension",
        gr128_degree2_modulus_coefficients::<16>(),
    );
    assert_extension_polynomial_serialization::<
        GaloisRing2kBinary128<32>,
        GaloisRingBinary128QuadraticExtension<32>,
    >(
        "GR(2^32, 128) degree-2 extension",
        gr128_degree2_modulus_coefficients::<32>(),
    );
}

#[cfg(feature = "non-prime")]
#[test]
fn binary_extension_polynomial_serialization_should_match_manual_canonical_encoding() {
    assert_extension_polynomial_serialization::<BinaryTowerField64, BinaryTower64QuarticExtension>(
        "Hekate BinaryTowerField64 degree-4 extension",
        BinaryTower64QuarticExtension::tower_modulus_coefficients().to_vec(),
    );
    assert_extension_polynomial_serialization::<
        BinaryTowerField128,
        BinaryTower128QuadraticExtension,
    >(
        "Hekate BinaryTowerField128 degree-2 extension",
        BinaryTower128QuadraticExtension::tower_modulus_coefficients().to_vec(),
    );
}

#[test]
fn prime_extension_polynomial_serialization_should_match_manual_canonical_encoding() {
    assert_extension_polynomial_serialization::<GoldilocksField, GoldilocksCubicExtension>(
        "Goldilocks degree-3 extension",
        vec![
            -GoldilocksField::from(2_u64),
            GoldilocksField::zero(),
            GoldilocksField::zero(),
            GoldilocksField::one(),
        ],
    );
    assert_extension_polynomial_serialization::<Mersenne127Field, Mersenne127QuadraticExtension>(
        "Mersenne127 degree-2 extension",
        vec![
            Mersenne127Field::one(),
            Mersenne127Field::zero(),
            Mersenne127Field::one(),
        ],
    );
}

#[cfg(feature = "non-prime")]
#[test]
fn binary_extension_element_serialization_should_use_hekate_canonical_wrapper() {
    let value64 = BinaryTower64QuarticExtension::new(
        BinaryTowerField64::from_raw(5),
        BinaryTowerField64::from_raw(7),
        BinaryTowerField64::from_raw(11),
        BinaryTowerField64::from_raw(13),
    );
    assert_eq!(
        serialize_extension_element::<BinaryTowerField64, BinaryTower64QuarticExtension>(value64),
        transcript_bytes(value64)
    );

    let value128 = BinaryTower128QuadraticExtension::new(
        BinaryTowerField128::from_raw(5),
        BinaryTowerField128::from_raw(0x1234_5678_9abc_def0_u128),
    );
    assert_eq!(
        serialize_extension_element::<BinaryTowerField128, BinaryTower128QuadraticExtension>(
            value128
        ),
        transcript_bytes(value128)
    );
}

#[test]
fn prime_extension_element_serialization_should_use_ark_canonical_wrapper() {
    let value64 = GoldilocksCubicExtension::new(
        GoldilocksField::from(5_u64),
        GoldilocksField::from(7_u64),
        GoldilocksField::from(11_u64),
    );
    assert_eq!(
        serialize_extension_element::<GoldilocksField, GoldilocksCubicExtension>(value64),
        transcript_bytes(value64)
    );

    let value128 = Mersenne127QuadraticExtension::new(
        Mersenne127Field::from(5_u64),
        Mersenne127Field::from(0x1234_5678_9abc_def0_u128),
    );
    assert_eq!(
        serialize_extension_element::<Mersenne127Field, Mersenne127QuadraticExtension>(value128),
        transcript_bytes(value128)
    );
}

#[cfg(feature = "non-prime")]
#[test]
fn gr_extension_challenge_sampling_should_match_manual_base_coefficients() {
    assert_extension_challenge_sampling::<
        GaloisRing2kBinary64<16>,
        GaloisRingBinary64CubicExtension<16>,
    >("GR(2^16, 64) degree-3 extension");
    assert_extension_challenge_sampling::<
        GaloisRing2kBinary64<32>,
        GaloisRingBinary64CubicExtension<32>,
    >("GR(2^32, 64) degree-3 extension");
    assert_extension_challenge_sampling::<
        GaloisRing2kBinary128<16>,
        GaloisRingBinary128QuadraticExtension<16>,
    >("GR(2^16, 128) degree-2 extension");
    assert_extension_challenge_sampling::<
        GaloisRing2kBinary128<32>,
        GaloisRingBinary128QuadraticExtension<32>,
    >("GR(2^32, 128) degree-2 extension");
}

#[test]
fn prime_extension_challenge_sampling_should_match_manual_base_coefficients() {
    assert_extension_challenge_sampling::<GoldilocksField, GoldilocksCubicExtension>(
        "Goldilocks degree-3 extension",
    );
    assert_extension_challenge_sampling::<Mersenne127Field, Mersenne127QuadraticExtension>(
        "Mersenne127 degree-2 extension",
    );
}

#[cfg(feature = "non-prime")]
#[test]
fn binary_extension_challenge_sampling_should_match_manual_base_coefficients() {
    assert_extension_challenge_sampling::<BinaryTowerField64, BinaryTower64QuarticExtension>(
        "Hekate BinaryTowerField64 degree-4 extension",
    );
    assert_extension_challenge_sampling::<BinaryTowerField128, BinaryTower128QuadraticExtension>(
        "Hekate BinaryTowerField128 degree-2 extension",
    );
}

#[cfg(feature = "non-prime")]
fn assert_gr64_degree3_modulus_shape<const K: u32>(case_name: &str) {
    let coefficients = extension_modulus_coefficients::<
        GaloisRing2kBinary64<K>,
        GaloisRingBinary64CubicExtension<K>,
    >();

    assert_eq!(
        coefficients,
        gr64_degree3_modulus_coefficients::<K>(),
        "{case_name} should use 1 + U + U^3"
    );
}

#[cfg(feature = "non-prime")]
fn gr64_degree3_modulus_coefficients<const K: u32>() -> Vec<GaloisRing2kBinary64<K>> {
    vec![
        GaloisRing2kBinary64::<K>::one(),
        GaloisRing2kBinary64::<K>::one(),
        GaloisRing2kBinary64::<K>::zero(),
        GaloisRing2kBinary64::<K>::one(),
    ]
}

#[cfg(feature = "non-prime")]
fn assert_gr128_degree2_modulus_shape<const K: u32>(case_name: &str) {
    let coefficients = extension_modulus_coefficients::<
        GaloisRing2kBinary128<K>,
        GaloisRingBinary128QuadraticExtension<K>,
    >();

    assert_eq!(
        coefficients,
        gr128_degree2_modulus_coefficients::<K>(),
        "{case_name} should use U^2 + U + lifted beta"
    );
}

#[cfg(feature = "non-prime")]
fn gr128_degree2_modulus_coefficients<const K: u32>() -> Vec<GaloisRing2kBinary128<K>> {
    vec![
        lifted_f2p128_beta::<K>(),
        GaloisRing2kBinary128::<K>::one(),
        GaloisRing2kBinary128::<K>::one(),
    ]
}

fn extension_modulus_coefficients<F, E>() -> Vec<F>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    E::modulus_coefficients()
}

#[cfg(feature = "non-prime")]
fn lifted_f2p128_beta<const K: u32>() -> GaloisRing2kBinary128<K> {
    let raw = LEGACY_BINARY128_BETA_TRACE_1;
    let mut coefficients = [0; 128];
    for (index, coefficient) in coefficients.iter_mut().enumerate() {
        *coefficient = ((raw >> index) & 1) as u64;
    }
    GaloisRing2kBinary128::<K>::from_coefficients(coefficients)
}

fn assert_extension_polynomial_serialization<F, E>(case_name: &str, coefficients: Vec<F>)
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    assert_eq!(
        serialize_extension_polynomial::<F, E>(),
        manual_extension_polynomial_serialization(&coefficients),
        "{case_name} should serialize from explicit base-coefficient encodings"
    );
}

fn manual_extension_polynomial_serialization<F>(coefficients: &[F]) -> Vec<u8>
where
    F: BfElement,
{
    let mut out = Vec::new();
    out.extend_from_slice(&(coefficients.len() as u64).to_be_bytes());
    for &coefficient in coefficients {
        let bytes = serialize_field_element(coefficient, TranscriptByteOrder::BigEndian);
        out.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
        out.extend_from_slice(&bytes);
    }
    out
}

fn assert_extension_challenge_sampling<F, E>(case_name: &str)
where
    F: TranscriptFieldElement,
    E: ExtensionChallengeField<F> + core::fmt::Debug + PartialEq,
{
    let config = HashTranscriptConfig {
        domain_separator: "BaseFoldPCS/v1".to_owned(),
        byte_order: TranscriptByteOrder::BigEndian,
        error_prefix: "BaseFoldHashTranscript".to_owned(),
    };
    let mut transcript = HashTranscript::new(config);
    transcript.absorb_bytes(b"phase-4-gr-extension-challenge-case");
    transcript.absorb_bytes(case_name.as_bytes());

    let label = "r/phase4";
    let actual =
        sample_extension_challenge::<F, E>(&transcript, label).expect("valid extension challenge");
    let expected_coefficients = (0..E::EXTENSION_DEGREE)
        .map(|index| transcript.challenge_field_element::<F>(&format!("ext/{label}/coeff/{index}")))
        .collect::<Vec<_>>();
    let expected =
        E::from_base_coefficients(&expected_coefficients).expect("manual coefficients are valid");

    assert_eq!(
        actual, expected,
        "{case_name} should sample each coefficient from ext/<label>/coeff/<i>"
    );
    assert_eq!(
        actual.base_coefficients(),
        expected_coefficients,
        "{case_name} should preserve the manually sampled base coefficients"
    );
}

fn manual_challenge_field_element<F: TranscriptFieldElement>(
    state: [u8; DIGEST_BYTES],
    config: &HashTranscriptConfig,
    label: &str,
) -> F {
    let mut stream = ManualChallengeStream::new(state, config, &format!("fe/{label}"));
    F::sample_from_challenge_bytes(&mut || stream.read_byte())
}

fn manual_challenge_index(
    state: [u8; DIGEST_BYTES],
    config: &HashTranscriptConfig,
    label: &str,
    upper_bound: usize,
) -> usize {
    let mut stream = ManualChallengeStream::new(state, config, &format!("idx/{label}"));
    let upper_bound_u64 = upper_bound as u64;
    let bits = u64::BITS as usize - (upper_bound_u64 - 1).leading_zeros() as usize;
    let byte_len = bits.div_ceil(8);
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    };

    loop {
        let mut candidate = 0_u64;
        for _ in 0..byte_len {
            candidate = (candidate << 8) | u64::from(stream.read_byte());
        }
        candidate &= mask;
        if candidate < upper_bound_u64 {
            return candidate as usize;
        }
    }
}

struct ManualChallengeStream {
    digest_state: [u8; DIGEST_BYTES],
    byte_order: TranscriptByteOrder,
    counter: u64,
    block: [u8; DIGEST_BYTES],
    offset: usize,
}

impl ManualChallengeStream {
    fn new(state: [u8; DIGEST_BYTES], config: &HashTranscriptConfig, label: &str) -> Self {
        let digest_state = manual_tagged_hash(0x20, &state, label.as_bytes(), config.byte_order);
        Self {
            digest_state,
            byte_order: config.byte_order,
            counter: 0,
            block: [0; DIGEST_BYTES],
            offset: DIGEST_BYTES,
        }
    }

    fn read_byte(&mut self) -> u8 {
        if self.offset == DIGEST_BYTES {
            let mut payload = Vec::with_capacity(8);
            match self.byte_order {
                TranscriptByteOrder::BigEndian => {
                    payload.extend_from_slice(&self.counter.to_be_bytes())
                }
                TranscriptByteOrder::LittleEndian => {
                    payload.extend_from_slice(&self.counter.to_le_bytes())
                }
            }
            self.block = manual_tagged_hash(0x21, &self.digest_state, &payload, self.byte_order);
            self.counter += 1;
            self.offset = 0;
        }
        let byte = self.block[self.offset];
        self.offset += 1;
        byte
    }
}

fn manual_tagged_hash(
    tag: u8,
    state: &[u8],
    payload: &[u8],
    byte_order: TranscriptByteOrder,
) -> [u8; DIGEST_BYTES] {
    let mut input = Vec::with_capacity(1 + state.len() + 8 + payload.len());
    input.push(tag);
    input.extend_from_slice(state);
    match byte_order {
        TranscriptByteOrder::BigEndian => {
            input.extend_from_slice(&(payload.len() as u64).to_be_bytes())
        }
        TranscriptByteOrder::LittleEndian => {
            input.extend_from_slice(&(payload.len() as u64).to_le_bytes())
        }
    }
    input.extend_from_slice(payload);
    *blake3::hash(&input).as_bytes()
}
