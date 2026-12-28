//! Offline tests for the `GNDQL` parser and stratified semi-naive Datalog engine.

use std::time::Instant;

use gndli_core::{Address, DEFAULT_RAM_SPACE, RevisionId};
use gndli_query::{
    Atom, DatalogEngine, FactStore, QueryBudget, QueryError, parse_program, run_query,
};

#[test]
fn parse_and_eval_basic_datalog() {
    let src = r#"
        // Line comment
        /* Block
           comment */
        fact edge(1, 2).
        fact edge(2, 3).
        edge(3, 4).
        rule reach(X, Y) :- edge(X, Y).
        rule reach(X, Z) :- reach(X, Y), edge(Y, Z).
        select X, Y from reach(X, Y) where X = 1 order by Y desc limit 2.
    "#;
    let store = FactStore::default();
    let results = run_query(&store, src, &QueryBudget::default()).expect("query succeeds");
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].columns, vec!["X", "Y"]);
    assert_eq!(
        results[0].rows,
        vec![
            vec![Atom::Int(1), Atom::Int(4)],
            vec![Atom::Int(1), Atom::Int(3)],
        ]
    );
}

#[test]
fn transitive_closure_plus_and_star_with_cycles() {
    let src = r#"
        fact e(1, 2).
        fact e(2, 3).
        fact e(3, 1).
        fact e(4, 5).
        fact e(6, 6).
        select X, Y from e+(X, Y) order by X asc.
        select X, Y from e*(X, Y) order by X asc.
    "#;
    let results = run_query(&FactStore::default(), src, &QueryBudget::default()).expect("tc ok");
    // e+: cycle {1,2,3} gives 9 pairs, 4->5 gives 1, 6->6 gives 1 => 11.
    assert_eq!(results[0].rows.len(), 11);
    // e*: adds (4,4) and (5,5) => 13.
    assert_eq!(results[1].rows.len(), 13);
}

#[test]
fn stratified_negation_and_builtins() {
    let mut store = FactStore::default();
    store.insert_fact("sym", vec![Atom::from("strcpy"), Atom::Uint(0x7)]);
    store.insert_fact("sym", vec![Atom::from("strlen"), Atom::Uint(0x4)]);
    store.insert_fact("sym", vec![Atom::from("printf"), Atom::Uint(0x1)]);
    store.insert_fact("safe", vec![Atom::from("strlen")]);
    store.insert_fact(
        "loc",
        vec![
            Atom::Addr(Address::new(DEFAULT_RAM_SPACE, 0x401000)),
            Atom::from("strcpy"),
        ],
    );

    let src = r#"
        rule flagged(N, L) :-
            sym(N, F),
            not safe(N),
            not starts_with(N, "pr"),
            contains(N, "cpy"),
            ends_with(N, "py"),
            matches_any(N, "strcpy|strcat"),
            bit_and_nz(F, 2),
            str_len(N, L),
            L >= 6.
        ?- flagged(N, L).
        select A from loc(A, "strcpy") where A = s0:0x401000.
    "#;
    let res = run_query(&store, src, &QueryBudget::default()).expect("builtins ok");
    assert_eq!(res[0].rows, vec![vec![Atom::from("strcpy"), Atom::Int(6)]]);
    assert_eq!(
        res[1].rows,
        vec![vec![Atom::Addr(Address::new(DEFAULT_RAM_SPACE, 0x401000))]]
    );
}

#[test]
fn rejects_unstratifiable_negation_and_aggregation_cycles() {
    let cases = [
        "fact q(1). p(X) :- q(X), not p(X).",
        "fact q(1). p(X) :- r(X). r(X) :- q(X), not s(X). s(X) :- p(X).",
        "fact p(1, 1). p(X, count()) :- p(X, _).",
    ];
    for src in cases {
        let err = run_query(&FactStore::default(), src, &QueryBudget::default())
            .expect_err("must reject unstratifiable cycle");
        match err {
            QueryError::UnstratifiableNegation { cycle } => {
                assert!(cycle.len() >= 2, "cycle too short: {cycle:?}");
                assert_eq!(cycle.first(), cycle.last(), "cycle not closed: {cycle:?}");
            }
            other => panic!("expected UnstratifiableNegation for `{src}`, got {other:?}"),
        }
    }
}

#[test]
fn rejects_unsafe_variables() {
    let cases = [
        "p(X) :- q(Y).",
        "p(X) :- not q(X).",
        "p(X) :- X > 5.",
        "p(_) :- q(1).",
        "select Z from q(X).",
    ];
    for src in cases {
        let err = run_query(&FactStore::default(), src, &QueryBudget::default())
            .expect_err("must reject unsafe variable");
        assert!(
            matches!(err, QueryError::UnsafeVariable { .. }),
            "expected UnsafeVariable for `{src}`, got {err:?}"
        );
    }
}

#[test]
fn rejects_arity_mismatch() {
    let err = run_query(
        &FactStore::default(),
        "fact a(1, 2). fact a(3).",
        &QueryBudget::default(),
    )
    .expect_err("must reject arity mismatch");
    assert!(matches!(err, QueryError::ArityMismatch { .. }));
}

#[test]
fn aggregations_count_min_max() {
    let src = r#"
        fact item("a", 10).
        fact item("a", 3).
        fact item("a", 25).
        fact item("b", 7).
        rule stats(K, count(), min(V), max(V)) :- item(K, V).
        rule empty_cnt(count()) :- missing(_).
        select * from stats(K, C, Mn, Mx) order by K asc.
        ?- empty_cnt(N).
    "#;
    let res = run_query(&FactStore::default(), src, &QueryBudget::default()).expect("agg ok");
    assert_eq!(
        res[0].rows,
        vec![
            vec![Atom::from("a"), Atom::Int(3), Atom::Int(3), Atom::Int(25)],
            vec![Atom::from("b"), Atom::Int(1), Atom::Int(7), Atom::Int(7)],
        ]
    );
    assert_eq!(res[1].rows, vec![vec![Atom::Int(0)]]);
}

#[test]
fn budget_exhausted_on_cartesian_blowup_and_results() {
    let mut store = FactStore::default();
    for i in 0..200i128 {
        store.insert_fact("a", vec![Atom::Int(i)]);
    }
    let budget = QueryBudget {
        max_facts_per_relation: 5_000,
        max_total_facts: 10_000,
        max_iterations: 100,
        max_results: 500,
    };
    let start = Instant::now();
    let err = run_query(&store, "rule big(X, Y, Z) :- a(X), a(Y), a(Z).", &budget)
        .expect_err("blowup must trip budget");
    assert!(matches!(err, QueryError::BudgetExhausted { .. }));
    assert!(start.elapsed().as_secs() < 5, "blowup took too long");

    let err2 = run_query(&store, "select X, Y from a(X), a(Y).", &budget)
        .expect_err("results cap must trip budget");
    assert!(matches!(
        err2,
        QueryError::BudgetExhausted { ref kind, .. } if kind == "max_results"
    ));
}

#[test]
fn ten_thousand_fact_indexed_join_is_fast() {
    let mut store = FactStore::default();
    for i in 0..10_000u128 {
        store.insert_fact("left_rel", vec![Atom::Uint(i), Atom::Uint(i + 1)]);
        store.insert_fact("right_rel", vec![Atom::Uint(i), Atom::Uint(i * 2)]);
    }
    let engine = DatalogEngine::new(QueryBudget {
        max_facts_per_relation: 50_000,
        max_total_facts: 200_000,
        max_iterations: 100,
        max_results: 20_000,
    });
    let start = Instant::now();
    let (_out, rep) = engine
        .run(
            &store,
            "select X, Y, Z from left_rel(X, Y), right_rel(X, Z) where X < 100.",
        )
        .expect("join ok");
    let elapsed_ms = start.elapsed().as_millis();
    assert_eq!(rep.results[0].rows.len(), 100);
    assert!(
        elapsed_ms < 2_000,
        "10k indexed join should be fast, took {elapsed_ms} ms"
    );
}

#[test]
fn determinism_across_shuffled_insertion_orders() {
    let rev = RevisionId {
        seq: 7,
        digest: [0xAB; 32],
    };
    let mut base_pairs: Vec<(i128, i128)> = Vec::new();
    for i in 0..40 {
        base_pairs.push((i, (i * 7 + 3) % 40));
    }
    let query = "rule r(X, Y) :- e+(X, Y), X < Y. select X, Y from r(X, Y).";
    let mut expected_digest = None;
    let mut expected_rows = None;

    let mut seed = 0x1234_5678_9abc_def0u64;
    for _trial in 0..10 {
        let mut pairs = base_pairs.clone();
        // Fisher-Yates shuffle with deterministic splitmix64.
        for i in (1..pairs.len()).rev() {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let j = (z as usize) % (i + 1);
            pairs.swap(i, j);
        }
        let mut store = FactStore::new(rev);
        for (a, b) in pairs {
            store.insert_fact("e", vec![Atom::Int(a), Atom::Int(b)]);
        }
        let (out, rep) = DatalogEngine::default()
            .run(&store, query)
            .expect("deterministic eval");
        let dig = out.digest();
        let rows = rep.results[0].rows.clone();
        match expected_digest {
            None => {
                expected_digest = Some(dig);
                expected_rows = Some(rows);
            }
            Some(ed) => {
                assert_eq!(dig, ed, "FactStore digest differed across shuffle");
                assert_eq!(Some(rows), expected_rows);
            }
        }
    }
}

#[test]
fn parser_fuzz_never_panics() {
    let malformed = [
        "",
        "   ",
        ".",
        "..",
        "...",
        "fact",
        "fact a(",
        "fact a(1, 2)",
        "fact a(99999999999999999999999999999999999999999999999999).",
        "fact a(-99999999999999999999999999999999999999999999999999).",
        "fact a(\"unterminated",
        "fact a(\"bad\\q\").",
        "fact a(\"bad\\xZZ\").",
        "fact a(\"\0\").",
        "/* unterminated comment",
        "rule a(X) :- ",
        "rule a(X) :- ((((b(X)))).",
        "rule A(X) :- b(X).",
        "select from a(X).",
        "select X from a(X) limit -1.",
        "select X from a(X) order by.",
        "fact a(0x).",
        "fact a(s999999:0x1).",
        "fact a(@0xffffffffffffffffffffffff).",
        "fact a(\"héllo 🌍\").",
        "\0\0\0",
        ":-",
        "?-",
        "rule a(X) :- b+(X, Y, Z).",
        "rule a(count(X)) :- b(X).",
        "rule a(min(1)) :- b(X).",
    ];
    for s in malformed {
        let _res = parse_program(s);
    }

    // Deep nesting must return Err(ParseError), never stack overflow.
    let deep = format!("rule a(X) :- {}b(X){}.", "(".repeat(200), ")".repeat(200));
    assert!(matches!(
        parse_program(&deep),
        Err(QueryError::ParseError { .. })
    ));

    // 1,000 deterministic pseudo-random byte/char mutations.
    let alphabet = "abcXYZ0129_(),.:-?!=<>\"\\/*+ \n\t@s\0";
    let chars: Vec<char> = alphabet.chars().collect();
    let mut seed = 0xfeed_face_cafe_babeu64;
    for _ in 0..1_000 {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let len = ((seed >> 16) as usize) % 64;
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            s.push(chars[(seed >> 32) as usize % chars.len()]);
        }
        let _res = parse_program(&s);
    }
}

#[test]
fn closure_helper_names_avoid_program_and_store_collisions() {
    // 1. User defines `a__tc` (both before/after `a+`!) and `a__tc_1`, plus `a__rtc` / `a__rtc_1`,
    //    and a 3-ary `b__tc` (which would fail arity checking if reused for `b+`).
    let src = r#"
        select X, Y from a+(X, Y) order by X asc.
        select X, Y from a*(X, Y) order by X asc.
        select X, Y from a__tc(X, Y) order by X asc.
        select X, Y from b+(X, Y) order by X asc.
        fact a(1, 2).
        fact a(2, 3).
        fact a__tc(9, 9).
        rule a__tc_1(X, Y) :- a(X, Y).
        fact a__rtc(8, 8).
        rule a__rtc_1(X, Y) :- a(X, Y).
        fact b(10, 20).
        fact b__tc(10, 20, 30).
    "#;
    let res = run_query(&FactStore::default(), src, &QueryBudget::default()).expect("no collision");
    assert_eq!(
        res[0].rows,
        vec![
            vec![Atom::Int(1), Atom::Int(2)],
            vec![Atom::Int(1), Atom::Int(3)],
            vec![Atom::Int(2), Atom::Int(3)],
        ],
        "a+ must not inherit user a__tc(9, 9)"
    );
    assert_eq!(
        res[1].rows.len(),
        6,
        "a* must not inherit user a__rtc(8, 8)"
    );
    assert_eq!(
        res[2].rows,
        vec![vec![Atom::Int(9), Atom::Int(9)]],
        "user a__tc must not be polluted by a+"
    );
    assert_eq!(res[3].rows, vec![vec![Atom::Int(10), Atom::Int(20)]]);

    // 2. Verify parse_program itself chooses `a__tc_2` and `a__rtc_2` cleanly.
    let prog = parse_program(src).expect("parse ok");
    let heads: std::collections::BTreeSet<&str> =
        prog.rules.iter().map(|r| r.head.name.as_str()).collect();
    assert!(heads.contains("a__tc_2"), "heads={heads:?}");
    assert!(heads.contains("a__rtc_2"), "heads={heads:?}");
    assert!(heads.contains("b__tc_1"), "heads={heads:?}");

    // 3. Pre-populated FactStore relations `c__tc` / `c__rtc` must also be avoided by run_query
    //    and DatalogEngine::run without leaking tuples or arity errors.
    let mut store = FactStore::default();
    store.insert_fact("c", vec![Atom::Int(1), Atom::Int(2)]);
    store.insert_fact("c__tc", vec![Atom::Int(99), Atom::Int(99)]);
    store.insert_fact("c__tc_1", vec![Atom::Int(1), Atom::Int(2), Atom::Int(3)]);
    store.insert_fact("c__rtc", vec![Atom::Int(77), Atom::Int(77)]);
    let q = "select X, Y from c+(X, Y). select X, Y from c*(X, Y). select X, Y from c__tc(X, Y).";
    let r2 = run_query(&store, q, &QueryBudget::default()).expect("store collision ok");
    assert_eq!(r2[0].rows, vec![vec![Atom::Int(1), Atom::Int(2)]]);
    assert_eq!(r2[1].rows.len(), 3);
    assert_eq!(r2[2].rows, vec![vec![Atom::Int(99), Atom::Int(99)]]);

    let (_updated, rep) = DatalogEngine::default()
        .run(&store, q)
        .expect("engine collision ok");
    assert_eq!(rep.results, r2);
}
