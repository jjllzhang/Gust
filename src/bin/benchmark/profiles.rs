//! Preflight for the default profiles without allocating code tables.

use super::{
    Args, BinaryField64, BinaryField128, GoldExt2, Goldilocks, Mersenne127, Pcs, hex, johnson,
};
use gust::{
    params::{Profile, Rate},
    profiles::{self, Code},
};
use serde_json::{Value, json};

pub(super) fn gust_receipt(code: Code, profile: &Profile) -> Value {
    let runtime = johnson::receipt(profile, code.ledger(profile.rate));
    let variant = if profile.rate == Rate::Fixed {
        "fixed"
    } else {
        "approved" // Retained label in the TSV receipt schema.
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

pub(super) fn preflight(args: &Args, code: Code) -> Value {
    let rate = args.rate();
    let seed = &args.seed.unwrap_or([0; 32]);
    let mu = args.mu;
    let ids = match code {
        Code::GoldRs | Code::GoldHfcRs => {
            Pcs::<Goldilocks, GoldExt2>::profile_ids(code, mu, seed, rate)
        }
        Code::M127HfcQa => Pcs::<Mersenne127, Mersenne127>::profile_ids(code, mu, seed, rate),
        Code::AddRs => Pcs::<BinaryField64, BinaryField128>::profile_ids(code, mu, seed, rate),
        Code::M127BaseFold => unreachable!("BaseFold has a shared setup"),
    };
    let mut result = gust_receipt(code, &code.profile(mu, rate));
    result["setup_id"] = json!(hex(&ids.setup));
    result["native_chain_id"] = json!(hex(&ids.native_chain));
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use gust::profiles::NativeHfc;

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
