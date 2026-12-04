use basefold_field::encoding::fixed_merkle_bytes;
#[cfg(feature = "non-prime")]
use basefold_field::BinaryTowerField64;
use basefold_field::{GoldilocksCubicExtension, GoldilocksField, Mersenne127Field};
use basefold_pcs::merkle::{
    commit_oracle, empty_raw_root, leaf_hash_input, root_with_count, root_with_count_input,
    verify_extension_multiproof, verify_multiproof, ExtensionMerkleTree, MerkleTree,
};

#[test]
fn leaf_hash_input_should_use_tag_big_endian_index_and_fixed_width_coeff_bytes() {
    check_leaf_input(GoldilocksField::from(0x8000_0000_0000_0005_u64));
    check_leaf_input(Mersenne127Field::from(
        0x7000_0000_0000_0000_0000_0000_0000_0005_u128,
    ));
    #[cfg(feature = "non-prime")]
    check_leaf_input(BinaryTowerField64::from_raw(
        (1_u64 << 0) | (1_u64 << 2) | (1_u64 << 63),
    ));
}

fn check_leaf_input<F: basefold_field::traits::BfElement>(value: F) {
    let index = 0x0102_0304_0506_0708_u64;
    let input = leaf_hash_input(index, value);

    let value_bytes = fixed_merkle_bytes(value);
    let mut expected = Vec::with_capacity(1 + 8 + value_bytes.len());
    expected.push(0x00);
    expected.extend_from_slice(&index.to_be_bytes());
    expected.extend_from_slice(&value_bytes);
    assert_eq!(input, expected);
}

#[test]
fn goldilocks_merkle_prover_and_verifier_use_canonical_little_endian_payloads() {
    type F = GoldilocksField;
    type E = GoldilocksCubicExtension;
    let raw = [
        1_u64,
        F::MODULUS - 2,
        0x0102_0304_0506_0708,
        17,
        F::MODULUS - 1,
        0,
    ];
    let [a, b, c, d, e, f] = raw.map(F::from);
    let base = [a, b];
    let extension = [E::new(a, b, c), E::new(d, e, f)];

    let base_payloads = [&raw[..1], &raw[1..2]].map(canonical_limbs);
    let ext_payloads = [&raw[..3], &raw[3..]].map(canonical_limbs);
    let expected_base = two_leaf_root([0x00, 0x01, 0x03], base_payloads, false);
    let expected_ext = two_leaf_root([0x30, 0x31, 0x33], ext_payloads, true);

    let tree = MerkleTree::build(&base);
    let ext_tree = ExtensionMerkleTree::build::<F, E>(&extension);
    assert_eq!(tree.root().as_bytes(), expected_base);
    assert_eq!(ext_tree.root().as_bytes(), expected_ext);
    let indices = [1];
    let proof = tree.open_many(&base, &indices).unwrap();
    let ext_proof = ext_tree.open_many::<F, E>(&extension, &indices).unwrap();
    // Open at the nonzero index so verification must hash the leaf and replay
    // its sibling path to the independently constructed canonical root.
    assert!(verify_multiproof(tree.root(), 2, &indices, &proof));
    assert!(verify_extension_multiproof::<F, E>(
        ext_tree.root(),
        2,
        &indices,
        &ext_proof
    ));
}

fn canonical_limbs(limbs: &[u64]) -> Vec<u8> {
    limbs.iter().flat_map(|&x| x.to_le_bytes()).collect()
}

fn two_leaf_root(
    [leaf, node, root]: [u8; 3],
    payloads: [Vec<u8>; 2],
    length_prefix: bool,
) -> [u8; 32] {
    let mut node_input = vec![node];
    for (index, payload) in payloads.into_iter().enumerate() {
        let mut input = vec![leaf];
        input.extend_from_slice(&(index as u64).to_be_bytes());
        if length_prefix {
            input.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        }
        input.extend_from_slice(&payload);
        node_input.extend_from_slice(blake3::hash(&input).as_bytes());
    }
    let mut root_input = vec![root];
    root_input.extend_from_slice(&2_u64.to_be_bytes());
    root_input.extend_from_slice(blake3::hash(&node_input).as_bytes());
    *blake3::hash(&root_input).as_bytes()
}

#[test]
fn root_with_count_should_hash_tag_count_and_raw_root() {
    let leaf_count = 0x0102_0304_0506_0708_u64;
    let raw_root = core::array::from_fn(|index| index as u8);

    let input = root_with_count_input(leaf_count, raw_root);
    let root = root_with_count(leaf_count, raw_root);

    let mut expected = Vec::with_capacity(1 + 8 + 32);
    expected.push(0x03);
    expected.extend_from_slice(&leaf_count.to_be_bytes());
    expected.extend(0_u8..32);

    assert_eq!(input, expected);
    assert_eq!(root.as_bytes(), *blake3::hash(&expected).as_bytes());
}

#[test]
fn empty_tree_should_use_empty_raw_root_and_wrapped_root() {
    let tree = MerkleTree::build::<Mersenne127Field>(&[]);
    let raw_root = empty_raw_root();

    assert_eq!(tree.leaf_count(), 0);
    assert_eq!(tree.raw_root(), raw_root);
    assert_eq!(tree.root(), root_with_count(0, raw_root));
    assert_eq!(commit_oracle::<Mersenne127Field>(&[]), tree.root());
}
