#![cfg(feature = "reference-gr-feanor")]

use basefold_field::reference_gr::{ReferenceGaloisRing, ReferenceGrError};

fn gr4_2() -> ReferenceGaloisRing {
    ReferenceGaloisRing::new_2k(2, &[1, 1, 1]).expect("x^2 + x + 1 is irreducible over F2")
}

#[test]
fn constructor_rejects_reducible_mod_two_polynomial() {
    let error = ReferenceGaloisRing::new_2k(2, &[1, 0, 1]).unwrap_err();

    assert_eq!(ReferenceGrError::ReducibleModuloTwo, error);
}

#[test]
fn generator_satisfies_lifted_defining_polynomial() {
    let ring = gr4_2();
    let theta = ring.generator();
    let theta_squared = ring.pow(&theta, 2);
    let relation = ring.add(&ring.add(&theta_squared, &theta), &ring.one());

    assert!(ring.is_zero(&relation));
}

#[test]
fn canonical_coefficients_match_feanor_reduction_relation() {
    let ring = gr4_2();
    let theta = ring.generator();
    let theta_squared = ring.pow(&theta, 2);

    assert_eq!(vec![3, 3], ring.coefficients(&theta_squared));
}

#[test]
fn additive_characteristic_is_two_power() {
    let ring = gr4_2();
    let one = ring.one();
    let two = ring.add(&one, &one);
    let four = ring.add(&two, &two);

    assert!(!ring.is_zero(&two));
    assert!(ring.is_zero(&four));
}

#[test]
fn unit_criterion_matches_nonzero_residue_mod_two() {
    let ring = gr4_2();

    for c0 in 0..ring.modulus() {
        for c1 in 0..ring.modulus() {
            let element = ring.from_coefficients(&[c0, c1]).unwrap();

            assert_eq!(
                ring.has_nonzero_residue_mod_two(&element),
                ring.is_unit(&element),
                "unit criterion mismatch for {c0} + {c1} theta"
            );
        }
    }
}

#[test]
fn unit_inverse_multiplies_to_one() {
    let ring = gr4_2();
    let one = ring.one();

    for c0 in 0..ring.modulus() {
        for c1 in 0..ring.modulus() {
            let element = ring.from_coefficients(&[c0, c1]).unwrap();
            let inverse = ring.inverse(&element);

            if ring.is_unit(&element) {
                let product = ring.mul(&element, &inverse.expect("unit should invert"));
                assert!(ring.eq(&one, &product));
            } else {
                assert!(inverse.is_none());
            }
        }
    }
}

#[test]
fn sampling_reduces_independent_little_endian_coefficients() {
    let ring = gr4_2();
    let element = ring
        .sample_from_le_coefficients(&[&[0xff], &[0x06, 0x01]])
        .unwrap();

    assert_eq!(vec![3, 2], ring.coefficients(&element));
}
