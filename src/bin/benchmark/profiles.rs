//! Preflight for the default profiles without allocating code tables.

use super::{
    Args, Binary128AddRs, BinaryField64, BinaryField128, GoldExt2, Goldilocks, Mersenne127, Pcs,
    TERMINAL_K, hex, johnson, profiles,
};
use gust::{
    params::{Profile, Rate},
    profiles::Code,
};
use serde_json::{Value, json};

pub(super) fn gust_receipt(code: Code, profile: &Profile) -> Value {
    let runtime = johnson::receipt(profile, code.ledger(profile.rate));
    let variant = if profile.rate == Rate::Fixed {
        "fixed"
    } else {
        "approved"
    };
    let mu = profile.mu.to_string();
    let selected = |tsv: &'static str| {
        tsv.lines()
            .skip(1)
            .filter(|row| {
                let c: Vec<_> = row.split('\t').take(5).collect();
                c[0] == code.field() && c[1] == code.family() && c[3] == variant && c[4] == mu
            })
            .collect::<Vec<_>>()
    };
    let totals = selected(profiles::TOTALS);
    let events = selected(profiles::EVENTS);
    let params = selected(profiles::PARAMETERS);
    let [total] = totals[..] else {
        panic!("missing or duplicate exact Gust total")
    };
    let c: Vec<_> = total.split('\t').collect();
    assert_eq!(c[7].parse::<usize>().unwrap(), runtime["totals"]["queries"]);
    assert_eq!(params.len(), profile.stages.len());
    assert_eq!(
        events.len(),
        runtime["challenge_rows"].as_array().unwrap().len()
    );
    let (bits, target) = if matches!(code, Code::M127BaseFold | Code::AddRs) {
        (c[15], "two-open-plus-setup")
    } else {
        (c[12], "rbr")
    };
    assert!(bits.parse::<f64>().unwrap() >= 100.0);
    let parity_table_bytes: u64 = profile
        .stages
        .iter()
        .map(|s| {
            // SparseParity stores a u32 support and one base-field symbol per tap.
            ((s.height - s.n) as u64) * s.w as u64 * (4 + c[8].parse::<u64>().unwrap())
        })
        .sum();
    json!({
        "status":"ready", "code":code.family(), "mu":profile.mu, "pow_requested":0, "pow_effective":0,
        "queries":runtime["totals"]["queries"], "query_unit":"columns-summed-across-trees",
        "tree_query_visits":profile.stages.iter().map(|s| s.queries).collect::<Vec<_>>(),
        "parity_table_bytes":parity_table_bytes,
        "security_scope":code.security(), "gust_receipt":runtime,
        "exact":{"total_row":total, "events":events, "parameters":params, "target":target, "bits":bits},
    })
}

fn add_rs128_receipt(profile: &Profile) -> Value {
    let code = Code::AddRs128;
    let mu = profile.mu;
    let rate = profile.rate;
    let ledger = code.ledger(rate);
    let runtime = johnson::receipt(profile, ledger);
    let bits = runtime["totals"]["two_open_plus_setup_bits"]
        .as_u64()
        .unwrap();
    assert!(bits >= profiles::ADD_RS128_SECURITY_BITS);
    assert!(profile.stages.iter().all(|s| s.degree == 1));
    let query_visits: Vec<_> = profile.stages.iter().map(|s| s.queries).collect();
    let parity_table_bytes: u64 = profile
        .stages
        .iter()
        .map(|s| ((s.height - s.n) as u64) * s.w as u64 * (4 + 16))
        .sum();
    json!({
        "status":"ready", "certification":profiles::ADD_RS128_STATUS,
        "security_scope":code.security(), "security_bits":bits, "code":code.family(), "mu":mu,
        "pow_requested":0, "pow_effective":0,
        "field":"binary128", "challenge_field":"binary128", "code_coefficient_field":"binary64",
        "parity_coefficient_field":"binary128",
        "challenge_degree":1, "first_leaf_symbol_bytes":16, "commitment_bytes":48,
        "terminal_elements":TERMINAL_K, "terminal_bytes":TERMINAL_K * 16,
        "query_unit":"columns-summed-across-trees", "queries":runtime["totals"]["queries"],
        "tree_query_visits":query_visits, "stages":code.geometry(mu, rate),
        "parity_table_bytes":parity_table_bytes,
        "gust_receipt":runtime, "certificate_target":"two-open-plus-setup",
    })
}

pub(super) fn preflight(args: &Args, code: Code) -> Value {
    let rate = args.rate();
    let seed = &args.seed_bytes().unwrap_or([0; 32]);
    let mu = args.mu;
    let ids = match code {
        Code::GoldRs | Code::GoldHfcRs => {
            Pcs::<Goldilocks, GoldExt2>::profile_ids(code, mu, seed, rate)
        }
        Code::M127HfcQa => Pcs::<Mersenne127, Mersenne127>::profile_ids(code, mu, seed, rate),
        Code::AddRs => Pcs::<BinaryField64, BinaryField128>::profile_ids(code, mu, seed, rate),
        Code::AddRs128 => Binary128AddRs::profile_ids(code, mu, seed, rate),
        Code::M127BaseFold => unreachable!("BaseFold has a shared setup"),
    };
    let profile = code.profile(mu, rate);
    let mut result = match code {
        Code::AddRs128 => add_rs128_receipt(&profile),
        _ => gust_receipt(code, &profile),
    };
    result["setup_id"] = json!(hex(&ids.setup));
    result["native_chain_id"] = json!(hex(&ids.native_chain));
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use gust::{fields::Sample, profiles::NativeHfc};

    #[test]
    fn add_rs128_production_schedule_reuses_exact_integers() {
        for (i, mu) in [24, 26, 28].into_iter().enumerate() {
            let seed = [55; 32];
            let mut bf128_ids = Vec::new();
            for (rate, expected) in [
                (Rate::Inflated, [310, 332, 451]),
                (Rate::Fixed, [826, 1036, 1040]),
            ] {
                let code = Code::AddRs128;
                let p = code.profile(mu, rate);
                let r = add_rs128_receipt(&p);
                let legacy = Code::AddRs.ledger(rate);
                let schedule = code.ledger(rate).params;
                assert_eq!(schedule.lines().count(), legacy.params.lines().count());
                for (new, old) in schedule.lines().zip(legacy.params.lines()).skip(1) {
                    let mut old: Vec<_> = old.split('\t').collect();
                    assert_eq!((old[0], old[16]), ("binary64", "2"));
                    old[0] = "binary128";
                    old[16] = "1";
                    assert_eq!(old.join("\t"), new);
                }
                assert_eq!(r["queries"], expected[i]);
                assert_eq!(r["terminal_bytes"], 4096);
                assert_eq!(r["certification"], "certified");
                assert_eq!(r["certificate_target"], "two-open-plus-setup");
                assert_eq!(r["security_bits"], 100);
                assert_eq!(r["parity_coefficient_field"], "binary128");
                assert_eq!(r["gust_receipt"]["totals"]["two_open_plus_setup_bits"], 100);
                assert_eq!(p.stages.last().unwrap().k, 256);
                assert!(code.geometry(mu, rate).iter().all(|s| s.symbol_bytes == 16));
                let sigma = [1, 16, 64, 256, 1024];
                for (j, s) in p.stages.iter().enumerate() {
                    assert_eq!(s.sigma, if rate == Rate::Fixed { 1 } else { sigma[j] });
                    assert_eq!((s.n, s.degree, s.pow_bits), (2 * s.k, 1, 0));
                }
                let a = Binary128AddRs::profile_ids(code, mu, &seed, rate);
                let b =
                    Pcs::<BinaryField64, BinaryField128>::profile_ids(Code::AddRs, mu, &seed, rate);
                assert_ne!(a.setup, b.setup);
                assert_eq!(a.native_chain, b.native_chain);
                bf128_ids.push(a);
            }
            assert_ne!(bf128_ids[0].setup, bf128_ids[1].setup);
            assert_eq!(bf128_ids[0].native_chain, bf128_ids[1].native_chain);
        }
    }

    #[test]
    fn add_rs128_fixture_is_raw_u128() {
        use gust::benchmark_fixture::{fixture, parse_case_seed, raw_u128};
        use p3_field::RawDataSerializable;

        assert!(parse_case_seed(&"AB".repeat(32)).is_err());
        let seed = parse_case_seed(&"42".repeat(32)).unwrap();
        let trial = 3;
        let (input, point) = super::super::trial_fixture::<BinaryField128, BinaryField128, _>(
            &seed,
            4,
            trial,
            BinaryField128::sample,
            BinaryField128::sample,
            None,
        )
        .unwrap();
        assert_eq!((input.len(), point.len()), (16, 4));
        // Golden vectors pin the original fixture stream.
        for (tag, values, digest, first) in [
            (
                b"message".as_slice(),
                input,
                "1844c699a4e9e01f39b2da18fc710ecbde4414c979c1a5b15eb81dffa4d0e871",
                0x0cb0e71fc18dab2391fe0e9a499c64418,
            ),
            (
                b"point".as_slice(),
                point,
                "5c52d9bec81bf8ddbc9dbe5e3f536023a13ca1dda086c67c2c627787d478b088",
                0x2360533f5ebe9dbcddf81bc8bed9525c,
            ),
        ] {
            let h = fixture(&seed, tag, trial);
            assert_eq!(h.finalize().to_hex().as_str(), digest);
            let mut tape = h.finalize_xof();
            for (i, x) in values.into_iter().enumerate() {
                let raw = raw_u128(&mut tape);
                if i == 0 {
                    assert_eq!(raw, first);
                }
                assert_ne!(raw >> 64, 0);
                assert!(x.into_bytes().into_iter().eq(raw.to_le_bytes()));
            }
        }

        let wide_trial = 0x0123_4567_89ab_cdefu64;
        let mut independent = blake3::Hasher::new_keyed(&seed);
        independent.update(b"gust/campaign/fixture/v1");
        independent.update(&[5, 0, 0, 0, 0, 0, 0, 0]);
        independent.update(b"point");
        independent.update(&[0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 0x01]);
        assert_eq!(
            fixture(&seed, b"point", wide_trial).finalize(),
            independent.finalize()
        );
    }

    #[test]
    fn production_ledgers_and_chain_ids() {
        for mu in [24, 26, 28] {
            for code in [
                Code::GoldRs,
                Code::GoldHfcRs,
                Code::M127HfcQa,
                Code::M127BaseFold,
                Code::AddRs,
            ] {
                let plan = code.profile(mu, Rate::Inflated);
                for rate in [Rate::Inflated, Rate::Fixed] {
                    let p = code.profile(mu, rate);
                    assert_eq!(p.stages.last().unwrap().k, 256);
                    assert_eq!(plan.stages[0].k, p.stages[0].k);
                    assert_eq!(gust_receipt(code, &p)["status"], "ready");
                }
            }
            for code in [Code::GoldHfcRs, Code::M127HfcQa] {
                let r = NativeHfc::load(code, mu);
                let seed = [55; 32];
                let chain = r.config.chain_id(&seed, true);
                for rate in [Rate::Inflated, Rate::Fixed] {
                    let id = if matches!(code, Code::GoldHfcRs) {
                        Pcs::<Goldilocks, GoldExt2>::profile_ids(code, mu, &seed, rate)
                    } else {
                        Pcs::<Mersenne127, Mersenne127>::profile_ids(code, mu, &seed, rate)
                    };
                    assert_eq!(chain, id.native_chain);
                }
            }
        }
    }
}
