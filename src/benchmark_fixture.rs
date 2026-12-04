//! Raw fixture contract for binary benchmark drivers, independent of their field bases.
//! Only `blake3` is needed to use these helpers in another driver.

pub fn parse_case_seed(hex: &str) -> Result<[u8; 32], &'static str> {
    if hex.len() != 64 || !hex.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return Err("case seed must be exactly 64 lowercase hex digits");
    }
    Ok(std::array::from_fn(|i| {
        u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()
    }))
}

/// Finalize for the stream identity, or use `finalize_xof` for its values.
/// The transcript is byte-for-byte Gust's fixture v1.
pub fn fixture(seed: &[u8; 32], tag: &[u8], trial: u64) -> blake3::Hasher {
    let mut h = blake3::Hasher::new_keyed(seed);
    h.update(b"gust/campaign/fixture/v1");
    h.update(&(tag.len() as u64).to_le_bytes());
    h.update(tag);
    h.update(&trial.to_le_bytes());
    h
}

/// No reduction, masking, or rejection: pass the raw bits to the native basis.
pub fn raw_u128(tape: &mut blake3::OutputReader) -> u128 {
    let mut bytes = [0; 16];
    tape.fill(&mut bytes);
    u128::from_le_bytes(bytes)
}
