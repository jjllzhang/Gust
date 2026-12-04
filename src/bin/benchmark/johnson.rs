//! Untimed reconciliation of Gust profiles with their frozen receipts.

use gust::params::{Ledger, Profile, TERMINAL_K};
use serde_json::{Map, Value, json};

pub(super) fn receipt(profile: &Profile, ledger: Ledger) -> Value {
    let mu = profile.mu.to_string();
    let selected = |tsv: &'static str| -> Vec<&'static str> {
        tsv.lines()
            .skip(1)
            .filter(|row| {
                let mut cells = row.split('\t');
                cells.next() == Some(profile.field) && cells.next() == Some(mu.as_str())
            })
            .collect()
    };
    let params = selected(ledger.params);
    let totals = selected(ledger.totals);
    let challenges = selected(ledger.challenges);
    let inflation = selected(ledger.inflation);
    assert_eq!(totals.len(), 1);
    let summary: Map<String, Value> = ledger
        .totals
        .lines()
        .next()
        .unwrap()
        .split('\t')
        .skip(2)
        .zip(totals[0].split('\t').skip(2))
        .map(|(key, value)| {
            (
                key.to_owned(),
                value
                    .parse::<usize>()
                    .map_or_else(|_| json!(value), |n| json!(n)),
            )
        })
        .collect();
    assert_eq!(params.len(), profile.stages.len());
    assert_eq!(inflation.len(), profile.stages.len());
    let total_queries = profile.stages.iter().map(|s| s.queries).sum::<usize>();
    assert_eq!(summary["queries"], total_queries);
    assert_eq!(summary["stages"], profile.stages.len());
    assert_eq!(summary["commit_points"], profile.commit_points);
    assert_eq!(summary["root_list"], profile.stages[0].list_size);
    assert_eq!(summary["final_message"], TERMINAL_K);
    let mut recorded = challenges.iter().map(|row| {
        let mut cols = row.split('\t').skip(2);
        let j = cols.next().unwrap().parse::<usize>().unwrap();
        let label = cols.next().unwrap();
        let bits = cols.next().unwrap().parse::<usize>().unwrap();
        (j, label, bits)
    });
    let mut floor = usize::MAX;
    let mut challenge = |j, label: &str| {
        let (stage, name, bits) = recorded.next().expect("missing challenge receipt");
        assert_eq!((stage, name), (j, label));
        floor = floor.min(bits);
        bits
    };
    if profile.commit_points != 0 {
        challenge(0, "commit.points");
        challenge(0, "open.initial_batch");
    }
    for (j, (s, inflated)) in profile.stages.iter().zip(&inflation).enumerate() {
        let want = [
            j,
            s.rows(),
            s.k,
            s.n,
            s.sigma,
            s.w,
            s.height,
            s.d_base,
            s.d_hat,
        ];
        assert!(
            inflated
                .split('\t')
                .skip(2)
                .take(want.len())
                .map(|v| v.parse::<usize>().unwrap())
                .eq(want)
        );
        for i in 0..s.bits() {
            for label in ["points", "alpha", "batch"] {
                challenge(j, &format!("BEEP{i}.{label}"));
            }
        }
        let query_bits = if j + 1 == profile.stages.len() {
            challenge(j, "terminal.query")
        } else {
            if s.shift_points != 0 {
                challenge(j, "shift.points");
            }
            challenge(j, "shift.batch");
            challenge(j, "shift.query")
        };
        assert!(query_bits >= summary["query_target_bits"].as_u64().unwrap() as usize);
    }
    assert!(recorded.next().is_none());
    assert_eq!(summary["rbr_bits"], floor);
    json!({
        "ledger": ledger.path,
        "totals": summary,
        "totals_row": totals[0],
        "params_rows": params,
        "challenge_rows": challenges,
        "inflation_rows": inflation,
        "stages": profile.stages.iter().map(|s| json!({
            "rows": s.rows(), "k": s.k, "n": s.n, "sigma": s.sigma, "weight": s.w,
            "columns": s.height, "queries": s.queries, "beep": s.beep_points, "ood": s.shift_points,
        })).collect::<Vec<_>>(),
    })
}
