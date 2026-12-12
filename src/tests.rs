use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use super::*;

fn pred(tag: usize, probability: f32) -> scan::Prediction {
    scan::Prediction { tag, probability }
}

fn span(bytes: std::ops::Range<usize>, category: Category, confidence: f32) -> Span {
    Span {
        bytes,
        category,
        confidence,
    }
}

fn wait_until(condition: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !condition() {
        assert!(Instant::now() < deadline, "condition not reached");
        std::thread::yield_now();
    }
}

fn model(workers: usize) -> Model {
    let dir = std::env::var_os("ASTRLINK_MODEL_DIR")
        .expect("set ASTRLINK_MODEL_DIR to the pinned model assets");
    Model::load(
        Path::new(&dir),
        Options {
            workers,
            ..Options::default()
        },
    )
    .unwrap()
}

#[test]
fn user_gets_typed_configuration_and_cancellation_failures() {
    let token = Cancellation::default();
    token.cancel();
    assert!(matches!(token.check(), Err(Error::Cancelled)));
    let options = Options {
        workers: 0,
        ..Options::default()
    };
    assert!(matches!(
        Model::load(Path::new("absent"), options),
        Err(Error::Configuration(_))
    ));
}

#[test]
fn user_gets_complete_bounded_window_coverage() {
    let cases: &[(usize, &[std::ops::Range<usize>])] = &[
        (0, &[]),
        (1, std::slice::from_ref(&(0..1))),
        (510, std::slice::from_ref(&(0..510))),
        (511, &[0..510, 382..511]),
        (892, &[0..510, 382..892]),
        (893, &[0..510, 382..892, 764..893]),
    ];
    for &(count, expected) in cases {
        assert_eq!(scan::windows(count), expected);
    }
}

fn turn_order(waiting: &[(&'static str, usize)]) -> Vec<&'static str> {
    let turns = turns::Turns::new(1);
    let order = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        let running = turns.take(1, || false).unwrap();
        for (i, &(name, left)) in waiting.iter().enumerate() {
            let (turns, order) = (&turns, &order);
            scope.spawn(move || {
                let _turn = turns.take(left, || false).unwrap();
                order.lock().unwrap().push(name);
            });
            wait_until(|| turns.snapshot() == (0, i + 1));
        }
        drop(running);
    });
    order.into_inner().unwrap()
}

#[test]
fn user_gets_turn_scheduling_priority_cancellation_and_lone_split() {
    assert_eq!(
        turn_order(&[("long", 5), ("short", 1), ("medium", 2)]),
        ["short", "medium", "long"]
    );
    assert_eq!(
        turn_order(&[("first", 2), ("second", 2)]),
        ["first", "second"]
    );

    let turns = turns::Turns::new(1);
    let cancel = Cancellation::default();
    std::thread::scope(|scope| {
        let running = turns.take(1, || false).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let (turns, cancel) = (&turns, &cancel);
        scope.spawn(move || {
            tx.send(turns.take(1, || cancel.check().is_err()).is_none())
                .unwrap()
        });
        wait_until(|| turns.snapshot() == (0, 1));
        cancel.cancel();
        assert!(rx.recv_timeout(Duration::from_secs(2)).unwrap());
        assert_eq!(turns.snapshot(), (0, 0));
        drop(running);
    });
    assert_eq!(turns.snapshot(), (1, 0));

    let turns = turns::Turns::new(3);
    let lone = turns.take(1, || false).unwrap();
    assert!(lone.split());
    assert_eq!(turns.snapshot(), (0, 0));
    drop(lone);
    assert_eq!(turns.snapshot(), (3, 0));
    let first = turns.take(2, || false).unwrap();
    assert!(!first.split());
    assert_eq!(turns.snapshot(), (2, 0));
    let beside = turns.take(1, || false).unwrap();
    assert!(!beside.split());
    assert_eq!(turns.snapshot(), (1, 0));
    assert!(!turns::Turns::new(1).take(1, || false).unwrap().split());
}

#[test]
fn user_gets_original_cause_in_tokenizer_error_chain() {
    use std::error::Error as _;

    let err = Error::Tokenizer {
        stage: "encode",
        source: Some(Box::new(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "tokenizer test failure",
        ))),
    };
    assert!(matches!(
        err,
        Error::Tokenizer {
            stage: "encode",
            ..
        }
    ));
    assert_eq!(
        err.to_string(),
        "tokenizer operation failed; verify the pinned tokenizer asset"
    );
    let src = err.source().unwrap();
    assert_eq!(src.to_string(), "tokenizer test failure");
    assert_eq!(
        src.downcast_ref::<std::io::Error>().unwrap().kind(),
        std::io::ErrorKind::InvalidData
    );
    let no_src = Error::Tokenizer {
        stage: "validate offsets",
        source: None,
    };
    assert!(no_src.source().is_none());
}

#[test]
fn user_gets_margin_stitched_predictions_across_overlapping_windows() {
    let pairs =
        |s: &[scan::Prediction]| -> Vec<_> { s.iter().map(|p| (p.tag, p.probability)).collect() };

    let overlap = scan::stitch(
        8,
        &[0..6, 2..8],
        &[
            Arc::from(vec![pred(1, 0.25); 6]),
            Arc::from(vec![pred(3, 0.75); 6]),
        ],
    );
    assert_eq!(
        pairs(&overlap),
        [
            (1, 0.25),
            (1, 0.25),
            (1, 0.25),
            (1, 0.25),
            (3, 0.75),
            (3, 0.75),
            (3, 0.75),
            (3, 0.75)
        ]
    );

    let ranges = scan::windows(640);
    assert_eq!(ranges, [0..510, 382..640]);
    let crossover = scan::stitch(
        640,
        &ranges,
        &[
            Arc::from(vec![pred(1, 0.25); 510]),
            Arc::from(vec![pred(3, 0.75); 258]),
        ],
    );
    assert_eq!(
        pairs(&crossover[442..449]),
        [
            (1, 0.25),
            (1, 0.25),
            (1, 0.25),
            (1, 0.25),
            (3, 0.75),
            (3, 0.75),
            (3, 0.75)
        ]
    );

    let short_tail = scan::stitch(
        8,
        &[0..7, 4..8],
        &[
            Arc::from(vec![pred(1, 0.25); 7]),
            Arc::from(vec![pred(3, 0.75); 4]),
        ],
    );
    assert_eq!(
        pairs(&short_tail),
        [
            (1, 0.25),
            (1, 0.25),
            (1, 0.25),
            (1, 0.25),
            (1, 0.25),
            (1, 0.25),
            (3, 0.75),
            (3, 0.75)
        ]
    );

    let mut first = vec![pred(0, 1.0); 510];
    let mut last = vec![pred(0, 1.0); 134];
    first[444] = pred(1, 0.875);
    first[445..].fill(pred(2, 0.75));
    last[62..64].fill(pred(3, 1.0));
    last[64..132].fill(pred(2, 0.625));
    let selected = scan::stitch(516, &[0..510, 382..516], &[first.into(), last.into()]);
    assert_eq!(selected.len(), 516);
    assert_eq!(
        pairs(&selected[443..447]),
        [(0, 1.0), (1, 0.875), (2, 0.75), (2, 0.625)]
    );
    assert_eq!(
        pairs(&selected[509..516]),
        [
            (2, 0.625),
            (2, 0.625),
            (2, 0.625),
            (2, 0.625),
            (2, 0.625),
            (0, 1.0),
            (0, 1.0)
        ]
    );
    let offsets: Vec<_> = (0..516).map(|i| (i, i + 1)).collect();
    assert_eq!(
        scan::decode(&offsets, &selected, 0.5),
        [span(444..514, Category::Email, 0.625)]
    );
}

#[test]
fn user_gets_bio_decoded_and_threshold_filtered_spans() {
    use Category::{Email, Phone};

    // Isolated I-tag starts a span.
    assert_eq!(
        scan::decode(&[(2, 5)], &[pred(2, 0.75)], 0.5),
        [span(2..5, Email, 0.75)]
    );
    // Consecutive B-tags produce separate spans.
    assert_eq!(
        scan::decode(&[(0, 3), (3, 6)], &[pred(1, 0.75), pred(1, 0.875)], 0.5),
        [span(0..3, Email, 0.75), span(3..6, Email, 0.875)]
    );
    // I-tag of a different category starts a new span.
    assert_eq!(
        scan::decode(
            &[(0, 2), (2, 4), (4, 7)],
            &[pred(1, 0.875), pred(4, 0.75), pred(4, 0.625)],
            0.5
        ),
        [span(0..2, Email, 0.875), span(2..7, Phone, 0.625)]
    );
    // O-tag terminates the active span.
    assert_eq!(
        scan::decode(
            &[(0, 2), (2, 4), (4, 6), (6, 8)],
            &[
                pred(1, 0.875),
                pred(2, 0.75),
                pred(0, 0.125),
                pred(2, 0.625)
            ],
            0.5
        ),
        [span(0..4, Email, 0.75), span(6..8, Email, 0.625)]
    );
    // Repeated offsets merge and zero-width offsets do not split spans.
    assert_eq!(
        scan::decode(
            &[(0, 3), (0, 3), (3, 3), (3, 6)],
            &[
                pred(1, 0.875),
                pred(2, 0.625),
                pred(0, 0.125),
                pred(2, 0.75)
            ],
            0.5
        ),
        [span(0..6, Email, 0.625)]
    );
    // Span confidence is the minimum token probability and filters whole spans.
    let offsets = [(0, 2), (2, 4), (4, 6), (7, 9)];
    let preds = [pred(1, 0.875), pred(2, 0.25), pred(2, 0.75), pred(3, 0.875)];
    assert_eq!(
        scan::decode(&offsets, &preds, 0.25),
        [span(0..6, Email, 0.25), span(7..9, Phone, 0.875)]
    );
    assert_eq!(
        scan::decode(&offsets, &preds, 0.5),
        [span(7..9, Phone, 0.875)]
    );
}

#[test]
fn user_gets_explicit_missing_and_corrupt_asset_failures() {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("astrlink-assets-{}-{unique}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let missing = Model::load(&dir, Options::default());
    let path = dir.join("model_int8.onnx");
    std::fs::write(&path, b"corrupt").unwrap();
    let truncated = Model::load(&dir, Options::default());
    std::fs::write(&path, vec![0_u8; 330_781]).unwrap();
    let wrong_hash = Model::load(&dir, Options::default());
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    assert!(matches!(missing, Err(Error::Io { path: p, .. }) if p == path));
    for result in [truncated, wrong_hash] {
        assert!(matches!(
            result,
            Err(Error::Integrity {
                file: "model_int8.onnx"
            })
        ));
    }
}

#[test]
#[ignore = "requires pinned assets; run explicitly with ASTRLINK_MODEL_DIR"]
fn user_gets_one_evaluation_for_repeated_window_sequences() {
    let mut session = model(1).session(16).unwrap();
    let cancel = Cancellation::default();
    let text = "hello ".repeat(637);
    let cold = session.scan(&text, 0.8, &cancel).unwrap();
    assert_eq!(cold.tokens, 1274);
    assert_eq!(cold.computed_windows, 1);
    assert_eq!(cold.cached_windows, 0);
    let hot = session.scan(&text, 0.8, &cancel).unwrap();
    assert_eq!(hot.computed_windows, 0);
    assert_eq!(hot.cached_windows, 3);
}

#[test]
#[ignore = "requires pinned assets; run explicitly with ASTRLINK_MODEL_DIR"]
fn user_keeps_the_fifo_order_across_repeated_windows() {
    let mut session = model(1).session(1).unwrap();
    let cancel = Cancellation::default();
    let text = format!("{}a b", "a b c d ".repeat(318));
    let first = session.scan(&text, 0.8, &cancel).unwrap();
    assert_eq!((first.tokens, first.computed_windows), (1274, 2));
    let second = session.scan(&text, 0.8, &cancel).unwrap();
    assert_eq!(second.cached_windows, 2);
}

#[derive(serde::Deserialize)]
struct Oracle {
    oracle: String,
    assets: std::collections::BTreeMap<String, String>,
    cases: Vec<Case>,
}

#[derive(serde::Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
    offsets: Vec<(usize, usize)>,
    logits: Vec<Vec<f32>>,
}

#[test]
#[ignore = "requires pinned assets; run explicitly with ASTRLINK_MODEL_DIR"]
fn user_gets_predictions_qualified_against_independent_onnx_runtime() {
    use sha2::{Digest, Sha256};

    let model = model(3);
    let oracle: Oracle = serde_json::from_str(include_str!("../testdata/oracle.json")).unwrap();
    assert!(!oracle.cases.is_empty() && !oracle.oracle.is_empty());
    let dir = std::env::var_os("ASTRLINK_MODEL_DIR").unwrap();
    assert_eq!(oracle.assets.len(), 3);
    for file in ["model_int8.onnx", "model_int8.onnx_data", "tokenizer.json"] {
        let bytes = std::fs::read(Path::new(&dir).join(file)).unwrap();
        assert_eq!(oracle.assets[file], format!("{:x}", Sha256::digest(bytes)));
    }
    let (mut max_error, mut labels_changed, mut rows) = (0.0_f32, 0usize, 0usize);
    for case in oracle.cases {
        let encoding = model.0.tokenizer.encode(case.text.as_str()).unwrap();
        assert_eq!(encoding.get_ids(), case.ids);
        assert_eq!(encoding.get_offsets(), case.offsets);
        let ids: Vec<u32> = std::iter::once(0).chain(case.ids).chain(Some(2)).collect();
        let actual = model
            .0
            .pool
            .install(|| model.0.net.logits(&ids, &AtomicBool::new(false), true))
            .unwrap();
        let unsplit = model
            .0
            .net
            .logits(&ids, &AtomicBool::new(false), false)
            .unwrap();
        assert!(
            actual
                .iter()
                .map(|x| x.to_bits())
                .eq(unsplit.iter().map(|x| x.to_bits())),
            "a split window must compute the same bits"
        );
        assert_eq!(actual.len(), case.logits.len() * 21);
        for (actual, expected) in actual.chunks_exact(21).zip(&case.logits) {
            assert_eq!(expected.len(), 21);
            assert!(expected.iter().all(|v| v.is_finite()) && actual.iter().all(|v| v.is_finite()));
            for (a, e) in actual.iter().zip(expected) {
                max_error = max_error.max((a - e).abs());
            }
            let argmax = |row: &[f32]| {
                row.iter()
                    .enumerate()
                    .rev()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0
            };
            labels_changed += usize::from(argmax(actual) != argmax(expected));
            rows += 1;
        }
    }
    println!("ORT reference: max_abs_error={max_error}, changed_labels={labels_changed}/{rows}");
    assert!(
        max_error <= 0.002,
        "maximum logit error {max_error} exceeds qualification limit"
    );
    assert_eq!(labels_changed, 0);
}

#[test]
#[ignore = "requires pinned assets; run explicitly with ASTRLINK_MODEL_DIR"]
fn user_gets_identical_serial_parallel_cached_and_edited_scans() {
    let one = model(1);
    let parallel = model(4);
    let cancel = Cancellation::default();
    let text = "联系人：张三，邮箱 zhangsan@example.com。 Alice: alice@example.org 👩🏽‍💻\n".repeat(24);
    let mut session = parallel.session(64).unwrap();
    let cold = session.scan(&text, 0.8, &cancel).unwrap();
    assert!(cold.tokens > 510 && !cold.spans.is_empty());
    assert_eq!(
        cold.spans,
        one.session(0)
            .unwrap()
            .scan(&text, 0.8, &cancel)
            .unwrap()
            .spans
    );
    let hot = session.scan(&text, 0.8, &cancel).unwrap();
    assert_eq!(hot.spans, cold.spans);
    assert_eq!(hot.computed_windows, 0);
    assert!(hot.cached_windows > 0);
    let example = "Contact alice@example.com.";
    let detected = session.scan(example, 0.8, &cancel).unwrap();
    assert!(detected.spans.iter().any(|s| {
        s.category == Category::Email && &example[s.bytes.clone()] == "alice@example.com"
    }));
    let changed = format!("{text} New contact: other@example.net.");
    let warm = session.scan(&changed, 0.8, &cancel).unwrap();
    let uncached = parallel
        .session(0)
        .unwrap()
        .scan(&changed, 0.8, &cancel)
        .unwrap();
    assert_eq!(warm.spans, uncached.spans);
    assert!(warm.cached_windows > 0);
    assert!(
        warm.spans
            .iter()
            .all(|s| changed.get(s.bytes.clone()).is_some())
    );
    let strict = session.scan(&changed, 1.0, &cancel).unwrap();
    assert_eq!(strict.computed_windows, 0);
    assert_eq!(
        strict.spans,
        warm.spans
            .iter()
            .filter(|s| s.confidence >= 1.0)
            .cloned()
            .collect::<Vec<_>>()
    );
    let mut separate = parallel.session(1).unwrap();
    assert_eq!(
        separate.scan(example, 0.8, &cancel).unwrap().cached_windows,
        0
    );
    assert_eq!(
        separate.scan(example, 0.8, &cancel).unwrap().cached_windows,
        1
    );
    separate
        .scan("Contact other@example.net.", 0.8, &cancel)
        .unwrap();
    assert_eq!(
        separate.scan(example, 0.8, &cancel).unwrap().cached_windows,
        0
    );
    session.clear_cache();
    let after_clear = session.scan(&text, 0.8, &cancel).unwrap();
    assert_eq!(after_clear.cached_windows, 0);
    assert_eq!(after_clear.spans, cold.spans);
    let cancelled = Cancellation::default();
    cancelled.cancel();
    assert!(matches!(
        session.scan(&text, 0.8, &cancelled),
        Err(Error::Cancelled)
    ));
    assert!(matches!(
        session.scan(&text, f32::NAN, &cancel),
        Err(Error::Configuration(_))
    ));
}

#[test]
#[ignore = "requires pinned assets; run explicitly with ASTRLINK_MODEL_DIR"]
fn scanning_a_cached_window_does_not_refresh_its_fifo_position() {
    let mut session = model(1).session(2).unwrap();
    let cancel = Cancellation::default();
    let mut scan = |text: &str| session.scan(text, 0.8, &cancel).unwrap();
    let newer = "Contact alice@example.com.";
    assert_eq!(scan(&"hello ".repeat(65)).computed_windows, 1);
    assert_eq!(scan(newer).computed_windows, 1);
    let mixed = scan(&"hello ".repeat(256));
    assert_eq!((mixed.computed_windows, mixed.cached_windows), (1, 1));
    assert_eq!(scan(newer).cached_windows, 1);
}

#[test]
#[ignore = "requires pinned assets; run explicitly with ASTRLINK_MODEL_DIR"]
fn user_gets_busy_and_input_limits_without_losing_admission() {
    let dir = std::env::var_os("ASTRLINK_MODEL_DIR").unwrap();
    let model = Model::load(
        Path::new(&dir),
        Options {
            workers: 1,
            max_in_flight: 1,
            ..Options::default()
        },
    )
    .unwrap();
    let mut session = model.session(0).unwrap();
    let cancel = Cancellation::default();
    let worker_cancel = cancel.clone();
    let mut worker_session = model.session(8).unwrap();
    let gate = model.0.turns.take(1, || false).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let result = worker_session.scan("hello world", 0.8, &worker_cancel);
        let _ = tx.send((result, worker_session));
    });
    wait_until(|| model.0.turns.snapshot().1 == 1);
    let competing = session.scan("", 0.8, &Cancellation::default());
    cancel.cancel();
    let (cancelled, mut worker_session) = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("cancelled scan did not settle within ten seconds");
    worker.join().unwrap();
    drop(gate);
    assert!(matches!(competing, Err(Error::Busy)));
    assert!(matches!(cancelled, Err(Error::Cancelled)));
    worker_session
        .scan("hello world", 0.8, &Cancellation::default())
        .unwrap();
    assert_eq!(model.0.active.load(Ordering::Relaxed), 0);
    let oversized = "x".repeat(model.0.options.max_bytes + 1);
    assert!(matches!(
        session.scan(&oversized, 0.8, &Cancellation::default()),
        Err(Error::InputLimit { unit: "byte", .. })
    ));
    assert_eq!(model.0.active.load(Ordering::Relaxed), 0);
    assert!(
        session
            .scan("", 0.8, &Cancellation::default())
            .unwrap()
            .spans
            .is_empty()
    );
    let limited = Model::load(
        Path::new(&dir),
        Options {
            max_tokens: 1,
            ..Options::default()
        },
    )
    .unwrap();
    let mut session = limited.session(0).unwrap();
    assert!(matches!(
        session.scan("one two three", 0.8, &Cancellation::default()),
        Err(Error::InputLimit {
            unit: "token",
            limit: 1
        })
    ));
    assert!(matches!(
        session.scan_batch(&["a", "a"], 0.8, &Cancellation::default()),
        Err(Error::InputLimit {
            unit: "token",
            limit: 1
        })
    ));
    assert!(session.scan("", 0.8, &Cancellation::default()).is_ok());
}

#[test]
#[ignore = "requires pinned assets; run explicitly with ASTRLINK_MODEL_DIR"]
fn user_gets_a_short_scan_before_the_rest_of_a_long_one() {
    let model = model(1);
    let cancel = Cancellation::default();
    let long_text = "Alice wrote to alice@example.org about the meeting. ".repeat(150);
    std::thread::scope(|scope| {
        let gate = model.0.turns.take(1, || false).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let (model, cancel) = (&model, &cancel);
        for (i, text) in [long_text.as_str(), "Contact alice@example.com."]
            .into_iter()
            .enumerate()
        {
            let tx = tx.clone();
            scope.spawn(move || {
                let scan = model.session(0).unwrap().scan(text, 0.8, cancel);
                tx.send((i, scan)).unwrap();
            });
            wait_until(|| model.0.turns.snapshot().1 == i + 1);
        }
        drop(gate);
        let (first, short) = rx.recv_timeout(Duration::from_secs(30)).unwrap();
        cancel.cancel();
        let (second, _) = rx.recv_timeout(Duration::from_secs(30)).unwrap();
        assert_eq!((first, second), (1, 0));
        assert!(
            short
                .unwrap()
                .spans
                .iter()
                .any(|s| s.category == Category::Email)
        );
    });
}

#[test]
#[ignore = "requires pinned assets; run explicitly with ASTRLINK_MODEL_DIR"]
fn email_range_survives_normalization_and_cache_reuse() {
    let model = model(1);
    let mut session = model.session(4).unwrap();
    for prefix in ["\u{1e}", "\u{1e}\u{1f}", "", "<s>\u{1e}", "™\u{1e}"] {
        let text = format!("{prefix}Contact alice@example.com.");
        let start = text.find("alice@example.com").unwrap();
        let scan = session.scan(&text, 0.8, &Cancellation::default()).unwrap();
        let email = scan
            .spans
            .iter()
            .find(|s| s.category == Category::Email)
            .unwrap();
        assert_eq!(email.bytes, start..start + "alice@example.com".len());
        if prefix.is_empty() {
            assert_eq!(scan.cached_windows, 1);
        }
    }
}

#[test]
#[ignore = "requires pinned assets; run explicitly with ASTRLINK_MODEL_DIR"]
fn scan_matches_magpie_cpu_reference_spans() {
    let text = concat!(
        "联系人：张三，电话 13800138000，邮箱 zhangsan@example.com。\n",
        "go 1.26\nrequire github.com/clipperhouse/uax29/v2 v2.2.0\n",
    );
    let scan = model(1)
        .session(0)
        .unwrap()
        .scan(text, 0.8, &Cancellation::default())
        .unwrap();
    let spans: Vec<_> = scan
        .spans
        .into_iter()
        .map(|s| (&text[s.bytes], s.category))
        .collect();
    assert_eq!(
        spans,
        [
            ("张三", Category::PrivatePerson),
            ("13800138000", Category::Phone),
            ("zhangsan@example.com", Category::Email),
        ]
    );
}

#[test]
#[ignore = "requires pinned assets; run explicitly with ASTRLINK_MODEL_DIR"]
fn batch_scans_keep_segment_offsets_order_and_cache_isolation() {
    let model = model(4);
    let cancel = Cancellation::default();
    let texts = [
        "Contact alice@example.com.",
        "",
        "张三，邮箱 zhangsan@example.com。",
        "Call Bob at bob@example.net.",
    ];
    let mut session = model.session(8).unwrap();
    let scans = session.scan_batch(&texts, 0.8, &cancel).unwrap();
    assert!(
        scans[0]
            .spans
            .iter()
            .any(|span| span.category == Category::Email
                && &texts[0][span.bytes.clone()] == "alice@example.com")
    );
    let mut independent = model.session(0).unwrap();
    let expected: Vec<_> = texts
        .iter()
        .map(|text| independent.scan(text, 0.8, &cancel).unwrap())
        .collect();
    assert_eq!(scans, expected);
    let cached = session.scan_batch(&texts, 0.8, &cancel).unwrap();
    for (hot, cold) in cached.iter().zip(&expected) {
        assert_eq!(hot.spans, cold.spans);
        assert_eq!(
            (hot.computed_windows, hot.cached_windows),
            (0, cold.computed_windows)
        );
    }
}

#[test]
#[ignore = "requires pinned assets; run explicitly with ASTRLINK_MODEL_DIR"]
fn identical_batch_windows_share_inference_without_sharing_offsets() {
    let texts = [
        "Contact alice@example.com.",
        "\u{1e}Contact alice@example.com.",
    ];
    let mut session = model(4).session(0).unwrap();
    let scans = session
        .scan_batch(&texts, 0.8, &Cancellation::default())
        .unwrap();
    assert_eq!(scans.iter().map(|s| s.computed_windows).sum::<usize>(), 1);
    for (text, scan) in texts.iter().zip(scans) {
        assert!(scan.spans.iter().any(
            |s| s.category == Category::Email && &text[s.bytes.clone()] == "alice@example.com"
        ));
    }
}
