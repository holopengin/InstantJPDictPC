use std::sync::Arc;

use super::*;
use crate::models::{
    BoundingBox, FormattedEntry, Gravity, GAP_CHAR,
};
use crate::overlay::double_tap;
use crate::overlay::gamepad::repeat_interval_ms;
use crate::overlay::glyph::{glyph_rect_points, vertical_glyph};
use crate::overlay::image_refit::{ImageRotation, ImageShareFit, Refit};
use crate::overlay_session::types::LookupCache;
use crate::util::component_table::ComponentTable;
use crate::util::kanji_variants::KanjiVariantTable;
use crate::util::oov_candidates::OovCandidates;
use crate::util::oov_suggestions::Source;
use crate::models::RotatedBox;

fn bbox(l: i32, t: i32, r: i32, b: i32) -> BoundingBox {
    BoundingBox::from_ltrb(l, t, r, b)
}

fn line(text: &str, char_boxes: Vec<BoundingBox>) -> LineResult {
    LineResult {
        text: text.to_string(),
        char_boxes,
        alternatives: text.chars().map(|c| vec![(c, 1.0)]).collect(),
        raw_alternatives: Vec::new(),
        ..Default::default()
    }
}

fn line_with_alternatives(
    text: &str,
    alternatives: Vec<Vec<(char, f32)>>,
    raw: Vec<Vec<(char, f32)>>,
) -> LineResult {
    LineResult {
        text: text.to_string(),
        alternatives,
        raw_alternatives: raw,
        is_vertical: true,
        ..Default::default()
    }
}

fn session_with_lines(lines: Vec<LineResult>) -> OverlaySession {
    let mut session = OverlaySession::new(1024, 768, 1024.0, 768.0);
    session.set_lines(lines, Vec::new());
    session
}

fn fixture_oov() -> OovCandidates {
    let mut text = String::from("仲:化 中\n伜:化 九 十\n");
    for i in 0..19 {
        text.push(char::from_u32(0x4E00 + i).expect("BMP"));
        text.push_str(":中\n");
    }
    for i in 0..29 {
        text.push(char::from_u32(0x5E00 + i).expect("BMP"));
        text.push_str(":水\n");
    }
    OovCandidates::new(ComponentTable::parse(&text))
}

fn panel_chars(ui: &AlternativesUiState) -> Vec<char> {
    ui.candidates.iter().map(|c| c.char).collect()
}

// ---------------------------------------------------------------------------
// Page install / cursor / selection / panels
// ---------------------------------------------------------------------------

#[test]
fn set_lines_clears_transient_state_and_rebuilds_globals_once() {
    let mut s = OverlaySession::new(1000, 800, 1000.0, 800.0);
    assert!(s.nav_dirty);
    s.set_lines(
        vec![
            line("あいう", vec![bbox(0, 0, 10, 10), bbox(10, 0, 20, 10), bbox(20, 0, 30, 10)]),
            line("えお", vec![bbox(0, 20, 10, 30), bbox(10, 20, 20, 30)]),
        ],
        vec![bbox(0, 0, 30, 10), bbox(0, 20, 20, 30)],
    );
    assert_eq!(s.generation, 1);
    assert_eq!(s.global_data_updates, 1);
    assert_eq!(s.active_all_chars, ["あ", "い", "う", "え", "お"]);
    assert_eq!(s.active_all_alternatives.len(), 5);
    assert_eq!(s.get_global_idx(1, 1), 4);
    assert_eq!(s.get_coords_from_global_idx(3), Some((1, 0)));
    assert_eq!(s.get_coords_from_global_idx(99), None);
    assert!(s.cursor.is_none());
    assert!(s.nav_dirty);
    assert!(s.nav_graph.is_none());
    assert_eq!(s.lookup_cache_len(), 0);

    // Second page clears an anchored selection and increments generation.
    s.ensure_cursor_position();
    assert_eq!(s.current_cursor(), Some((0, 0)));
    s.lookup_cache_put("x", LookupOutcome { matches: vec![], max_len: 0 });
    s.set_lines(vec![line("か", vec![bbox(0, 0, 10, 10)])], vec![]);
    assert_eq!(s.generation, 2);
    assert!(s.cursor.is_none());
    assert_eq!(s.lookup_cache_len(), 0);
    assert_eq!(s.global_data_updates, 2);
}

#[test]
fn ensure_cursor_picks_the_first_nonempty_line() {
    let mut s = session_with_lines(vec![
        LineResult::default(),
        line("あ", vec![]),
        line("い", vec![]),
    ]);
    s.ensure_cursor_position();
    assert_eq!(s.current_cursor(), Some((1, 0)));
    assert_eq!(s.highlight_coords(), &[(1, 0)]);
}

#[test]
fn move_selection_wraps_lines_clamps_chars_and_taps_the_new_spot() {
    let mut s = session_with_lines(vec![
        line("あい", vec![bbox(0, 0, 10, 10), bbox(10, 0, 20, 10)]),
        line("うえ", vec![bbox(0, 20, 10, 30), bbox(10, 20, 20, 30)]),
    ]);
    s.set_cursor(0, 1);
    let effects = s.move_selection(1, 0);
    assert_eq!(s.current_cursor(), Some((0, 1)), "char clamps at end");
    assert!(matches!(effects.as_slice(), [Effect::RequestLookup { line: 0, char_idx: 1, .. }]));
    let _ = s.move_selection(0, 1);
    assert_eq!(s.current_cursor(), Some((1, 1)));
    let _ = s.move_selection(-1, 0);
    assert_eq!(s.current_cursor(), Some((1, 0)));
    let _ = s.move_selection(0, 1);
    assert_eq!(s.current_cursor(), Some((1, 0)), "line clamps at end");
}

#[test]
fn tap_outside_and_close_panel_walk_layers_and_only_emit_close_at_the_end() {
    let mut s = session_with_lines(vec![line("食", vec![bbox(0, 0, 10, 10)])]);
    assert!(matches!(
        s.tap_glyph(0, 0).as_slice(),
        [Effect::RequestLookup { line: 0, char_idx: 0, .. }]
    ));
    assert_eq!(s.panel, Panel::Lookup);
    assert_eq!(s.view_snapshot().panel, Some(Panel::Lookup));
    assert!(s.tap_outside().is_empty());
    assert_eq!(s.panel, Panel::Closed);
    assert!(s.current_lookup.is_none());
    assert!(matches!(s.tap_outside().as_slice(), [Effect::CloseOverlay]));
    // close_panel when already closed is a no-op, no CloseOverlay.
    assert!(s.close_panel().is_empty());

    // Alternatives -> Lookup -> Closed.
    let mut s = session_with_lines(vec![line("食", vec![bbox(0, 0, 10, 10)])]);
    assert!(matches!(
        s.open_alternatives(0, 0).as_slice(),
        [Effect::RequestPreview { line: 0, char_idx: 0 }]
    ));
    assert_eq!(s.panel, Panel::Alternatives);
    assert!(s.tap_outside().is_empty());
    assert_eq!(s.panel, Panel::Lookup);
    assert!(s.close_panel().is_empty());
    assert_eq!(s.panel, Panel::Closed);
    assert!(matches!(s.close_layer().as_slice(), [Effect::CloseOverlay]));

    // Manual layer is consumed first without closing the alternatives panel.
    let mut s = session_with_lines(vec![line("食", vec![bbox(0, 0, 10, 10)])]);
    s.open_alternatives(0, 0);
    s.manual_active = true;
    assert!(s.close_layer().is_empty());
    assert!(!s.manual_active);
    assert_eq!(s.panel, Panel::Alternatives);
}

#[test]
fn tap_blank_routes_to_alternatives_without_lookup() {
    let mut s = session_with_lines(vec![line_with_alternatives(
        "私\u{25CC}う",
        vec![vec![('私', 1.0)], vec![(GAP_CHAR, 0.0)], vec![('う', 1.0)]],
        vec![vec![('、', 0.7), ('。', 0.5)]],
    )]);
    let effects = s.tap_glyph(0, 1);
    assert_eq!(
        effects,
        vec![Effect::RequestPreview { line: 0, char_idx: 1 }]
    );
    assert_eq!(s.panel, Panel::Alternatives);
    assert_eq!(s.alternatives_anchor, Some(Cursor::new(0, 1)));
    assert!(s.lookup_state == LookupState::Idle);
    let ui = s.alternatives_ui_state(None, None).expect("blank panel");
    assert_eq!(panel_chars(&ui)[0], GAP_CHAR);
    assert!(ui.candidates[0].is_selected);
    assert!(panel_chars(&ui).len() > 1);
    assert!(panel_chars(&ui).contains(&'、'));
}

// ---------------------------------------------------------------------------
// Alternatives: blank, LM, OOV, variants, update_character
// ---------------------------------------------------------------------------

fn pack_lm(entries: &[(&str, u16)]) -> Vec<u8> {
    let mut records: Vec<([u16; 4], u16)> = entries
        .iter()
        .map(|(ngram, count)| {
            let mut units = [0u16; 4];
            for (i, ch) in ngram.chars().enumerate() {
                units[i] = ch as u16;
            }
            (units, *count)
        })
        .collect();
    records.sort_by(|a, b| a.0.cmp(&b.0));
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0x314D_4C43u32.to_le_bytes());
    bytes.extend_from_slice(&(records.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&500u32.to_le_bytes());
    for (units, count) in records {
        for unit in units {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        bytes.extend_from_slice(&count.to_le_bytes());
    }
    bytes
}

#[test]
fn blank_list_without_model_keeps_evidence_order_and_head_source() {
    let s = session_with_lines(vec![line_with_alternatives(
        "私\u{25CC}う",
        vec![vec![('私', 1.0)], vec![(GAP_CHAR, 0.0)], vec![('う', 1.0)]],
        vec![vec![('、', 0.7), ('。', 0.5)]],
    )]);
    let ui = s.alternatives_ui_state(Some(0), Some(1)).expect("blank");
    assert_eq!(panel_chars(&ui), vec![GAP_CHAR, '、', '。']);
    assert!(ui.show_manual_input);
    assert_eq!(ui.candidates[0].source, Source::Head);
    assert!(ui.candidates[1..].iter().all(|c| c.source == Source::Head));
    // Older shape: table never grew.
    let s = session_with_lines(vec![line_with_alternatives(
        "私\u{25CC}う",
        vec![vec![('私', 1.0)]],
        vec![],
    )]);
    let ui = s.alternatives_ui_state(Some(0), Some(1)).expect("fallback");
    assert_eq!(panel_chars(&ui)[0], GAP_CHAR);
    assert_eq!(panel_chars(&ui)[1], '、');
    assert!(panel_chars(&ui).contains(&'は'));
}

#[test]
fn installed_model_ranks_blank_entries_and_marks_them_lm() {
    let toy = pack_lm(&[
        ("私", 100),
        ("の", 200),
        ("を", 50),
        ("は", 30),
        ("、", 80),
        ("。", 70),
        ("私の", 40),
    ]);
    let lm = Arc::new(CharLm::from_bytes(toy).expect("toy lm"));
    let mut s = session_with_lines(vec![line_with_alternatives(
        "私\u{25CC}う",
        vec![vec![('私', 1.0)], vec![(GAP_CHAR, 0.0)], vec![('う', 1.0)]],
        vec![vec![('、', 0.7), ('。', 0.5)]],
    )]);
    s.install_char_lm(Some(lm));
    let ui = s.alternatives_ui_state(Some(0), Some(1)).expect("blank");
    assert_eq!(ui.candidates[0].char, GAP_CHAR);
    assert_eq!(ui.candidates[0].source, Source::Head);
    assert!(ui.candidates[1..].iter().all(|c| c.source == Source::Lm));
    assert_eq!(ui.candidates[1].char, '、');

    // The shipped Aozora model (skipped if not present): after 今日 the
    // context prior prefers は over the recogniser's first を.
    let path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .join("assets/lm/char_lm.bin");
    let Some(lm) = CharLm::load(&path) else {
        return;
    };
    let mut s = session_with_lines(vec![line_with_alternatives(
        "今日\u{25CC}",
        vec![
            vec![('今', 1.0)],
            vec![('日', 1.0)],
            vec![(GAP_CHAR, 0.0)],
        ],
        vec![vec![('を', 0.9)], vec![('は', 0.8)]],
    )]);
    s.install_char_lm(Some(Arc::new(lm)));
    let ui = s.alternatives_ui_state(Some(0), Some(2)).expect("blank");
    let chars = panel_chars(&ui);
    assert_eq!(chars[0], GAP_CHAR);
    assert_eq!(chars[1], 'は');
    assert_eq!(chars[2], 'を');
}

#[test]
fn oov_and_variant_suggestions_are_appended_with_their_sources() {
    let mut s = session_with_lines(vec![line_with_alternatives(
        "仲",
        vec![vec![('仲', 1.0)]],
        vec![],
    )]);
    s.install_oov_candidates(Some(Arc::new(fixture_oov())));
    let ui = s.alternatives_ui_state(Some(0), Some(0)).expect("panel");
    assert_eq!(panel_chars(&ui), vec!['仲', '伜']);
    assert_eq!(ui.candidates[0].source, Source::Head);
    assert_eq!(ui.candidates[1].source, Source::Components);
    assert_eq!(
        ui.candidates.iter().filter(|c| c.is_selected).map(|c| c.char).collect::<Vec<_>>(),
        vec!['仲']
    );

    let mut s = session_with_lines(vec![line_with_alternatives(
        "掴",
        vec![vec![('掴', 1.0)]],
        vec![],
    )]);
    s.install_kanji_variants(Some(Arc::new(KanjiVariantTable::parse("摑\t掴\n"))));
    let ui = s.alternatives_ui_state(Some(0), Some(0)).expect("panel");
    assert_eq!(panel_chars(&ui), vec!['掴', '摑']);
    assert_eq!(ui.candidates[1].source, Source::Variant);

    // Ordinary char with both tables unchanged: no components/variants.
    let mut s = session_with_lines(vec![line_with_alternatives(
        "あい",
        vec![vec![('あ', 1.0), ('い', 0.5)]],
        vec![],
    )]);
    s.install_oov_candidates(Some(Arc::new(fixture_oov())));
    s.install_kanji_variants(Some(Arc::new(KanjiVariantTable::parse("摑\t掴\n"))));
    let ui = s.alternatives_ui_state(Some(0), Some(0)).expect("panel");
    assert_eq!(panel_chars(&ui), vec!['あ', 'い']);

    // Blank with both tables installed still gets no component expansion.
    let mut s = session_with_lines(vec![line_with_alternatives(
        "私\u{25CC}う",
        vec![vec![('私', 1.0)], vec![(GAP_CHAR, 0.0)], vec![('う', 1.0)]],
        vec![vec![('、', 0.7), ('。', 0.5)]],
    )]);
    s.install_oov_candidates(Some(Arc::new(fixture_oov())));
    s.install_kanji_variants(Some(Arc::new(KanjiVariantTable::parse("摑\t掴\n"))));
    let ui = s.alternatives_ui_state(Some(0), Some(1)).expect("blank");
    assert_eq!(panel_chars(&ui), vec![GAP_CHAR, '、', '。']);
}

#[test]
fn update_character_writes_override_reranks_filled_blank_and_relooks_up() {
    let mut s = session_with_lines(vec![line_with_alternatives(
        "私\u{25CC}う",
        vec![vec![('私', 1.0)], vec![(GAP_CHAR, 0.0)], vec![('う', 1.0)]],
        vec![vec![('、', 0.7), ('の', 0.6)]],
    )]);
    let updates_before = s.global_data_updates;
    let effects = s.update_character(0, 1, 'の');
    assert_eq!(s.lines[0].text, "私のう");
    assert_eq!(s.lines[0].overrides.get(&1), Some(&('の', 1.0)));
    assert_eq!(s.global_data_updates, updates_before + 1);
    assert!(s.nav_dirty);
    assert!(matches!(
        effects.as_slice(),
        [Effect::RequestLookup { line: 0, char_idx: 1, .. }]
    ));
    // Filled blank keeps its list: placeholder + evidence, new char selected.
    let ui = s.alternatives_ui_state(Some(0), Some(1)).expect("filled blank list");
    let chars = panel_chars(&ui);
    assert_eq!(chars[0], GAP_CHAR);
    assert!(chars.contains(&'の') && chars.contains(&'、'));
    let selected: Vec<char> = ui
        .candidates
        .iter()
        .filter(|c| c.is_selected)
        .map(|c| c.char)
        .collect();
    assert_eq!(selected, vec!['の']);
    // Non-blank edit also writes an override.
    s.update_character(0, 0, '公');
    assert_eq!(s.lines[0].overrides.get(&0), Some(&('公', 1.0)));
    assert_eq!(s.lines[0].text, "公のう");
}

#[test]
fn select_alternative_and_navigate_alternatives_use_the_assembled_list() {
    let mut s = session_with_lines(vec![line_with_alternatives(
        "あ",
        vec![vec![('あ', 1.0), ('い', 0.5), ('う', 0.2)]],
        vec![],
    )]);
    s.open_alternatives(0, 0);
    // Portrait: horizontal axis moves, vertical declines.
    assert_eq!(s.navigate_alternatives(GamepadAction::NavigateRight, false), Some('い'));
    assert_eq!(s.navigate_alternatives(GamepadAction::NavigateDown, false), None);
    // Landscape: vertical axis moves, horizontal declines.
    assert_eq!(s.navigate_alternatives(GamepadAction::NavigateDown, true), Some('い'));
    assert_eq!(s.navigate_alternatives(GamepadAction::NavigateRight, true), None);
    // Boundary returns None.
    assert_eq!(s.navigate_alternatives(GamepadAction::NavigateLeft, false), None);
    // Apply (navigate + select) updates character and opens lookup.
    let effects = s.navigate_alternatives_apply(GamepadAction::NavigateRight, false);
    assert_eq!(s.lines[0].text, "い");
    assert_eq!(s.lines[0].overrides.get(&0), Some(&('い', 1.0)));
    assert_eq!(s.panel, Panel::Lookup);
    assert!(matches!(
        effects.as_slice(),
        [Effect::RequestLookup { line: 0, char_idx: 0, .. }]
    ));
    // Selecting the current char from alternatives returns to lookup.
    s.open_alternatives(0, 0);
    assert_eq!(s.panel, Panel::Alternatives);
    assert!(s.select_alternative('い').is_empty());
    assert_eq!(s.panel, Panel::Lookup);
}

// ---------------------------------------------------------------------------
// Lookup cache / two-phase API / DB features
// ---------------------------------------------------------------------------

fn outcome(term: &str, max_len: usize) -> LookupOutcome {
    LookupOutcome {
        matches: vec![FormattedEntry {
            term: term.to_string(),
            reading_groups: Vec::new(),
            deinflection: None,
            dictionary_name: Some("Test".to_string()),
            bookmark: None,
            bookmark_saved: false,
        }],
        max_len,
    }
}

#[test]
fn lookup_cache_is_lru_24_and_peek_does_not_change_order() {
    let mut cache = LookupCache::new(LOOKUP_CACHE_SIZE);
    for i in 0..LOOKUP_CACHE_SIZE {
        cache.put(format!("w{i}"), outcome(&format!("t{i}"), 1));
    }
    assert_eq!(cache.len(), LOOKUP_CACHE_SIZE);
    // Touch w0 so w1 becomes the least recently used.
    assert!(cache.get("w0").is_some());
    cache.put("w24", outcome("t24", 1));
    assert_eq!(cache.len(), LOOKUP_CACHE_SIZE);
    assert!(!cache.contains("w1"), "w1 was least recently used and evicted");
    assert!(cache.contains("w0"));
    assert!(cache.contains("w24"));
    // peek does not touch order.
    let before = cache.windows().iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert!(cache.peek("w2").is_some());
    let after = cache.windows().iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(before, after);
    assert_eq!(cache.windows().last().copied(), Some("w24"));
}

#[test]
fn prepare_lookup_hits_the_cache_without_any_worker_request() {
    let mut s = session_with_lines(vec![line("あ", vec![bbox(0, 0, 10, 10)])]);
    let cached = outcome("あ", 1);
    s.lookup_cache_put("あ", cached.clone());
    let plan = s.prepare_lookup(0, 0).expect("plan");
    assert_eq!(plan.window, "あ");
    assert_eq!(plan.global_idx, 0);
    assert_eq!(plan.cached, Some(cached));
    assert_eq!(s.lookup_cache_len(), 1);
    assert_eq!(s.lookup_state, LookupState::Ready);
    let snapshot = s.current_lookup.as_ref().expect("applied snapshot");
    assert_eq!(snapshot.word, "あ");
    assert_eq!(snapshot.max_len, 1);
    assert_eq!(snapshot.entries[0].term, "あ");
    assert_eq!(snapshot.generation, s.generation);
    // A tap on the cached window emits no RequestLookup.
    assert!(s.tap_glyph(0, 0).is_empty());
    assert_eq!(s.lookup_state, LookupState::Ready);
}

#[test]
fn lookup_window_strips_fullwidth_spaces_and_lookup_failed_negatively_caches() {
    let mut s = session_with_lines(vec![line(
        "食\u{3000}べる",
        vec![
            bbox(0, 0, 10, 10),
            bbox(10, 0, 20, 10),
            bbox(20, 0, 30, 10),
            bbox(30, 0, 40, 10),
        ],
    )]);
    assert_eq!(s.lookup_window(0, 0), Some(("食べる".to_string(), 0)));
    let plan = s.prepare_lookup(0, 0).expect("plan");
    assert_eq!(plan.window, "食べる");
    assert!(plan.cached.is_none());
    assert_eq!(s.lookup_state, LookupState::Pending { token: plan.token });
    assert!(s.view_snapshot().loading);
    // Idempotent while pending (host can re-prepare for worker input).
    let plan2 = s.prepare_lookup(0, 0).expect("same plan");
    assert_eq!(plan2.token, plan.token);
    assert_eq!(plan2.active_all_chars.len(), 4);
    // Failure caches an empty outcome and clears loading state.
    assert!(s.lookup_failed(0, 0, plan.token).is_empty());
    assert_eq!(s.lookup_state, LookupState::Empty);
    assert_eq!(s.lookup_cache_len(), 1);
    let negative = s.lookup_cache_peek("食べる").expect("negative cache");
    assert!(negative.matches.is_empty());
    assert_eq!(negative.max_len, 0);
    assert!(s.current_lookup.as_ref().is_some_and(|cur| cur.entries.is_empty()));
    // Revisit hits the negative cache without a lookup request.
    let plan3 = s.prepare_lookup(0, 0).expect("cached plan");
    assert!(plan3.cached.is_some());
    assert!(s.tap_glyph(0, 0).is_empty());
    // Stale tokens are ignored.
    let mut s = session_with_lines(vec![line("あ", vec![bbox(0, 0, 10, 10)])]);
    let first = s.prepare_lookup(0, 0).unwrap();
    let second = s.prepare_lookup(0, 0).unwrap();
    assert_eq!(first.token, second.token);
    let stale_token = first.token.wrapping_sub(1).max(1);
    s.apply_lookup(0, 0, stale_token, outcome("古", 1));
    assert!(s.current_lookup.is_none(), "stale token ignored");
    // Invalidate drops the cache.
    s.invalidate_lookup_cache();
    assert_eq!(s.lookup_cache_len(), 0);
}

#[test]
fn fullwidth_space_expands_selection_and_highlight_and_word() {
    let mut s = session_with_lines(vec![line(
        "食\u{3000}べる",
        vec![
            bbox(0, 0, 10, 10),
            bbox(10, 0, 20, 10),
            bbox(20, 0, 30, 10),
            bbox(30, 0, 40, 10),
        ],
    )]);
    // Synthetic outcome as the shared lookup returns it: max_len expanded for
    // the removed U+3000 (4 chars in the original stream).
    s.lookup_cache_put("食べる", outcome("食べる", 4));
    s.tap_glyph(0, 0);
    assert_eq!(s.selection_len, 4);
    assert_eq!(
        s.highlight_coords(),
        &[(0, 0), (0, 1), (0, 2), (0, 3)]
    );
    let snapshot = s.view_snapshot();
    assert_eq!(snapshot.selection.as_ref().unwrap().length, 4);
    assert_eq!(snapshot.lookup.as_ref().unwrap().word, "食べる");
    assert_eq!(snapshot.lookup.as_ref().unwrap().max_len, 4);
}

// ---------------------------------------------------------------------------
// Nav graph (lazy, cap, fallback)
// ---------------------------------------------------------------------------

fn nav_page() -> Vec<LineResult> {
    let top = "あいうえおか";
    let bottom = "かきくけこさ";
    vec![
        line(
            top,
            (0..6)
                .map(|c| bbox(100 + c * 32, 100, 124 + c * 32, 124))
                .collect(),
        ),
        line(
            bottom,
            (0..6)
                .map(|c| bbox(100 + c * 32, 180, 124 + c * 32, 204))
                .collect(),
        ),
    ]
}

#[test]
fn nav_graph_is_lazy_capped_and_falls_back_to_same_line_navigation() {
    let mut s = session_with_lines(nav_page());
    assert!(s.nav_graph.is_none());
    assert_eq!(s.nav_graph_builds, 0);
    s.ensure_cursor_position();
    assert_eq!(s.current_cursor(), Some((0, 0)));
    assert!(s.navigate(GamepadAction::NavigateDown));
    assert_eq!(s.current_cursor(), Some((1, 0)));
    assert_eq!(s.nav_graph_builds, 1);
    assert_eq!(s.nav_graph.as_ref().unwrap().n, 12);
    assert!(s.navigate(GamepadAction::NavigateUp));
    assert_eq!(s.current_cursor(), Some((0, 0)));
    assert_eq!(s.nav_graph_builds, 1, "graph reused while clean");
    assert!(s.navigate(GamepadAction::NavigateRight));
    assert_eq!(s.current_cursor(), Some((0, 1)));

    // Editing marks dirty; next navigation rebuilds once.
    let updates = s.global_data_updates;
    let _ = s.update_character(0, 4, 'A');
    assert_eq!(s.global_data_updates, updates + 1);
    assert!(s.nav_dirty);
    s.ensure_cursor_position();
    s.set_cursor(0, 0);
    assert!(s.navigate(GamepadAction::NavigateRight));
    assert_eq!(s.nav_graph_builds, 2);

    // <5 boxes: no graph, same-line fallback only.
    let mut small = session_with_lines(vec![line("あい", vec![bbox(0, 0, 10, 10), bbox(10, 0, 20, 10)])]);
    small.ensure_cursor_position();
    assert!(small.navigate(GamepadAction::NavigateRight));
    assert_eq!(small.current_cursor(), Some((0, 1)));
    assert!(!small.navigate(GamepadAction::NavigateRight));
    assert!(!small.navigate(GamepadAction::NavigateDown));
    assert!(small.nav_graph.is_none());
}

fn long_line_session(chars: usize) -> OverlaySession {
    let boxes: Vec<BoundingBox> = (0..chars)
        .map(|i| bbox(100 + i as i32, 100, 101 + i as i32, 124))
        .collect();
    let text: String = "あ".repeat(chars);
    let mut line = LineResult {
        text,
        char_boxes: boxes,
        ..Default::default()
    };
    line.alternatives = line.text.chars().map(|c| vec![(c, 1.0)]).collect();
    let mut s = OverlaySession::new(1024, 768, 1024.0, 768.0);
    s.set_lines(vec![line], Vec::new());
    s
}

#[test]
fn nav_graph_box_cap_is_inclusive_and_over_cap_falls_back() {
    let mut over = long_line_session(MAX_NAV_BOXES + 1);
    over.ensure_cursor_position();
    assert!(over.navigate(GamepadAction::NavigateRight));
    assert!(over.nav_graph.is_none(), "over cap must not build");
    assert_eq!(over.active_all_chars.len(), MAX_NAV_BOXES + 1);
    assert_eq!(over.current_cursor(), Some((0, 1)));
    assert!(!over.navigate(GamepadAction::NavigateDown));

    let mut exact = long_line_session(MAX_NAV_BOXES);
    exact.ensure_cursor_position();
    assert!(exact.navigate(GamepadAction::NavigateRight));
    assert_eq!(exact.nav_graph.as_ref().map(|g| g.n), Some(MAX_NAV_BOXES));
    over.nav_dirty = false;
    // A second navigate does not rebuild after the cap rejection.
    let builds = over.nav_graph_builds;
    assert!(!over.navigate(GamepadAction::NavigateDown));
    assert_eq!(over.nav_graph_builds, builds);
}

// ---------------------------------------------------------------------------
// Geometry: gravity / transforms / nearest glyph / refit
// ---------------------------------------------------------------------------

#[test]
fn gravity_follows_android_halves_with_the_correct_fit_transform() {
    let mut s = OverlaySession::new(1000, 800, 1000.0, 800.0);
    s.set_image_size(1000, 800);
    let cam = CameraState::default();
    assert_eq!(
        s.update_gravity(&bbox(100, 300, 200, 400), &cam),
        Gravity::End
    );
    assert_eq!(s.last_landscape_gravity, Gravity::End);
    assert_eq!(
        s.update_gravity(&bbox(900, 300, 1000, 400), &cam),
        Gravity::Start
    );

    let mut p = OverlaySession::new(800, 1000, 800.0, 1000.0);
    p.set_image_size(800, 1000);
    assert_eq!(
        p.update_gravity(&bbox(300, 100, 400, 200), &cam),
        Gravity::Bottom
    );
    assert_eq!(
        p.update_gravity(&bbox(300, 900, 400, 1000), &cam),
        Gravity::Top
    );

    // Letterboxed image: fit scale 1.6, offset x 100. A box at image x=300 is
    // at screen x=580 (right half) even though 300 < 500 raw.
    let mut letterboxed = OverlaySession::new(500, 500, 1000.0, 800.0);
    assert_eq!(letterboxed.image_fit().0, 1.6);
    assert_eq!(letterboxed.image_fit().1, 100.0);
    assert_eq!(letterboxed.image_fit().2, 0.0);
    let (sx, sy) = letterboxed.screen_from_image(300.0, 100.0, &cam);
    assert!((sx - 580.0).abs() < 1e-4 && (sy - 160.0).abs() < 1e-4);
    let (ix, iy) = letterboxed.image_from_screen(sx, sy, &cam);
    assert!((ix - 300.0).abs() < 1e-3 && (iy - 100.0).abs() < 1e-3);
    // Landscape: right half -> Start (opposite the tap).
    assert_eq!(
        letterboxed.update_gravity(&bbox(200, 0, 400, 100), &cam),
        Gravity::Start
    );
    // Camera pan shifts the screen center into the other half.
    let panned = CameraState { scale: 1.0, tx: -400.0, ty: 0.0 };
    assert_eq!(
        letterboxed.update_gravity(&bbox(200, 0, 400, 100), &panned),
        Gravity::End
    );

    // Status-bar inset rule.
    let s = OverlaySession::new(0, 0, 800.0, 1000.0);
    assert_eq!(s.dictionary_top_inset(Gravity::Top, 196), 196);
    assert_eq!(s.dictionary_top_inset(Gravity::Start, 196), 196);
    assert_eq!(s.dictionary_top_inset(Gravity::End, 196), 196);
    assert_eq!(s.dictionary_top_inset(Gravity::Bottom, 196), 0);
    assert_eq!(s.dictionary_top_inset(Gravity::Top, 0), 0);
}

#[test]
fn nearest_glyph_uses_padded_boxes_and_nearest_centre() {
    let mut s = session_with_lines(vec![
        line("あい", vec![bbox(0, 0, 40, 40), bbox(40, 0, 80, 40)]),
        line("う", vec![bbox(0, 60, 40, 100)]),
    ]);
    s.ensure_cursor_position();
    // Dead centre of the first glyph.
    assert_eq!(s.nearest_glyph(20.0, 20.0, 1.0), Some((0, 0)));
    // Between the two first-row glyphs but nearer the second centre.
    assert_eq!(s.nearest_glyph(61.0, 20.0, 1.0), Some((0, 1)));
    // Inside the padded margin (density 1: pad 2..8; box_h 40 -> pad 6).
    assert_eq!(s.nearest_glyph(43.0, 43.0, 1.0), Some((0, 1)));
    assert_eq!(s.nearest_glyph(20.0, 120.0, 1.0), None);
    assert_eq!(s.nearest_glyph(200.0, 200.0, 1.0), None);
    assert_eq!(s.nearest_glyph(20.0, 80.0, 1.0), Some((1, 0)));
    // Mobile glyph_rect mapping parity.
    assert_eq!(
        glyph_rect_points([100.0, 100.0, 140.0, 180.0], 0.5),
        (44.0, 44.0, 32.0, 52.0)
    );
}

#[test]
fn refit_moves_boxes_and_quads_and_identity_is_a_noop() {
    let rect = bbox(10, 20, 30, 40);
    let quad = RotatedBox::new(20.0, 30.0, 20.0, 20.0, 0.0, 1.0);
    let mut l = line("あ", vec![bbox(10, 20, 15, 40)]);
    l.quad = Some(quad);
    l.overrides.insert(0, ('あ', 1.0));
    let mut s = OverlaySession::new(100, 100, 100.0, 100.0);
    s.set_lines(vec![l], vec![rect.clone()]);
    let _ = s.rebuild_nav_if_dirty();
    assert!(!s.nav_dirty);
    let updates = s.global_data_updates;
    let builds = s.nav_graph_builds;

    // Same-size identity changes nothing (counters/nav included).
    assert!(s.refit(&Refit {
        scale_x: 1.0,
        scale_y: 1.0,
        offset_x: 0.0,
        offset_y: 0.0
    }).is_empty());
    assert_eq!(s.global_data_updates, updates);
    assert!(!s.nav_dirty);
    assert_eq!(s.line_boxes[0], rect);

    let refit = Refit { scale_x: 2.0, scale_y: 2.0, offset_x: 10.0, offset_y: 20.0 };
    assert!(s.refit(&refit).is_empty());
    assert_eq!(s.line_boxes[0], bbox(30, 60, 70, 100));
    assert_eq!(s.lines[0].char_boxes[0], bbox(30, 60, 40, 100));
    let moved = s.lines[0].quad.expect("quad kept");
    let corners = moved.corners();
    assert!((corners[0].0 - 30.0).abs() < 0.01 && (corners[0].1 - 60.0).abs() < 0.01);
    assert!((corners[1].0 - 70.0).abs() < 0.01 && (corners[1].1 - 60.0).abs() < 0.01);
    assert!((corners[3].0 - 30.0).abs() < 0.01 && (corners[3].1 - 100.0).abs() < 0.01);
    assert_eq!(s.lines[0].text, "あ", "run text kept");
    assert_eq!(s.lines[0].overrides.get(&0), Some(&('あ', 1.0)));
    assert_eq!(s.global_data_updates, updates + 1);
    assert!(s.nav_dirty);
    assert!(s.cursor.is_none());
    assert_eq!(s.panel, Panel::Closed);
    assert_eq!(s.nav_graph_builds, builds, "lazy nav build");

    // ImageShareFit placements that the transform came from.
    let before = ImageRotation::fit_rotated(3024, 4032, 1080, 2400, 0);
    let after = ImageRotation::fit_rotated(3024, 4032, 2400, 1080, 0);
    let r = ImageShareFit::refit(&before, &after);
    assert!(r.scale_x > 0.0 && r.scale_y > 0.0);
    assert!(!r.is_identity());
}

// ---------------------------------------------------------------------------
// Double tap / gamepad / copy / snapshot
// ---------------------------------------------------------------------------

#[test]
fn double_tap_and_gamepad_helpers_are_shared() {
    let next = double_tap::toggle(1.0, 0.0, 0.0, 100.0, 200.0);
    assert_eq!(next.scale, 2.5);
    assert!((100.0 - (100.0 * next.scale + next.trans_x)).abs() < 1e-3);
    assert_eq!(double_tap::toggle(2.5, 0.0, 0.0, 0.0, 0.0).scale, 1.0);
    assert_eq!(
        crate::overlay::resolve_gamepad_action_name("KEYCODE_BUTTON_A", false),
        Some(GamepadAction::Confirm)
    );
    assert_eq!(
        crate::overlay::resolve_gamepad_action_name("KEYCODE_BUTTON_A", true),
        Some(GamepadAction::Back)
    );
    assert_eq!(repeat_interval_ms(20), 50);
    assert_eq!(vertical_glyph('ー'), '︱');
}

#[test]
fn copy_targets_and_neighbour_menu_use_the_lookup_and_confirm_inside_overlay() {
    let mut s = session_with_lines(vec![line("食べる", vec![
        bbox(0, 0, 10, 10),
        bbox(10, 0, 20, 10),
        bbox(20, 0, 30, 10),
    ])]);
    s.lookup_cache_put(
        "食べる",
        LookupOutcome {
            matches: vec![FormattedEntry {
                term: "食べる".to_string(),
                reading_groups: Vec::new(),
                deinflection: None,
                dictionary_name: Some("JMdict".to_string()),
                bookmark: None,
                bookmark_saved: false,
            }],
            max_len: 3,
        },
    );
    s.tap_glyph(0, 0);
    let targets = s.copy_targets(0, 0);
    assert_eq!(targets.len(), 1, "highlight equals headword -> deduped");
    assert_eq!(targets[0].value, "食べる");
    let menu = s.neighbour_copy_menu(0, 0);
    assert_eq!(
        menu.iter().map(|t| t.label.as_str()).collect::<Vec<_>>(),
        vec!["Copy highlight", "Copy character", "Copy word"]
    );
    assert_eq!(
        menu.iter().map(|t| t.value.as_str()).collect::<Vec<_>>(),
        vec!["食べる", "食", "食べる"]
    );
    // A chip away from the lookup anchor offers only its character.
    let other = s.neighbour_copy_menu(0, 1);
    assert_eq!(other.len(), 1);
    assert_eq!(other[0].label, "Copy character");
    assert_eq!(other[0].value, "べ");
    let effects = copy_target_effects(&targets[0]);
    assert_eq!(
        effects[0],
        Effect::Clipboard {
            value: "食べる".to_string(),
            label: "lookup-highlight".to_string()
        }
    );
    assert_eq!(effects[1], Effect::Toast { text: "食べる copied".to_string() });
}

#[test]
fn snapshot_is_camel_case_serialisable_and_round_trips() {
    let mut s = session_with_lines(vec![line(
        "食べる",
        vec![bbox(100, 100, 132, 132), bbox(132, 100, 164, 132), bbox(164, 100, 196, 132)],
    )]);
    s.lookup_cache_put("食べる", outcome("食べる", 3));
    s.status = "3 ln | 3 chr | 12ms".to_string();
    s.progress = Some(0.5);
    s.face = FontFace::Serif;
    s.show_pitch = true;
    s.show_diff = true;
    s.toast = Some("食べる copied".to_string());
    s.tap_glyph(0, 0);
    let snapshot = s.view_snapshot();
    assert_eq!(snapshot.image_width, 1024);
    assert_eq!(snapshot.selection.as_ref().unwrap().char_idx, 0);
    assert_eq!(snapshot.selection.as_ref().unwrap().length, 3);
    assert_eq!(snapshot.panel, Some(Panel::Lookup));
    let json = s.view_snapshot_json();
    let value: serde_json::Value = serde_json::from_str(&json).expect("json");
    assert_eq!(value["selection"]["char"], 0);
    assert_eq!(value["selection"]["length"], 3);
    assert_eq!(value["lookup"]["maxLen"], 3);
    assert_eq!(value["lookup"]["word"], "食べる");
    assert_eq!(value["lookup"]["entries"][0]["term"], "食べる");
    assert_eq!(value["lines"][0]["charBoxes"][0]["x"], 100);
    assert_eq!(value["lines"][0]["boxes"][0][0], 100.0);
    assert_eq!(value["lines"][0]["glyphScale"], 1.0);
    assert_eq!(value["lines"][0]["halfWidth"][0], false);
    assert_eq!(value["face"], "serif");
    assert_eq!(value["showPitch"], true);
    assert_eq!(value["showDiff"], true);
    assert_eq!(value["neighbors"]["selectedChar"], 0);
    assert_eq!(value["neighbors"]["lines"][0]["chars"][0], "食");
    assert!(value["alternatives"].is_null());
    assert_eq!(value["panel"], "lookup");
    let back: ViewSnapshot = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, snapshot);
}

#[test]
fn snapshot_alternatives_carries_source_strings_and_manual_flags() {
    let mut s = session_with_lines(vec![line_with_alternatives(
        "仲",
        vec![vec![('仲', 1.0)]],
        vec![],
    )]);
    s.install_oov_candidates(Some(Arc::new(fixture_oov())));
    s.open_alternatives(0, 0);
    s.set_manual_active(true);
    let snap = s.view_snapshot();
    let alt = snap.alternatives.expect("alternatives snapshot");
    assert_eq!(alt.line, 0);
    assert_eq!(alt.char_idx, 0);
    assert!(alt.manual);
    assert!(alt.manual_active);
    assert_eq!(alt.candidates[0].ch, "仲");
    assert_eq!(alt.candidates[0].source, "head");
    assert_eq!(alt.candidates[1].ch, "伜");
    assert_eq!(alt.candidates[1].source, "components");
    let value: serde_json::Value = serde_json::from_str(&s.view_snapshot_json()).unwrap();
    assert_eq!(value["alternatives"]["candidates"][1]["char"], "伜");
    assert_eq!(value["alternatives"]["manualActive"], true);
    assert_eq!(value["panel"], "alternatives");
}

#[test]
fn manual_layer_is_consumed_by_back_before_the_panel() {
    let mut s = session_with_lines(vec![line("仲", vec![bbox(0, 0, 10, 10)])]);
    s.set_cursor(0, 0);
    let effects = s.open_manual();
    assert!(matches!(effects.as_slice(), [Effect::RequestPreview { .. }]));
    assert_eq!(s.panel, Panel::Alternatives);
    assert!(s.manual_active);
    assert!(s.close_layer().is_empty());
    assert!(!s.manual_active);
    assert_eq!(s.panel, Panel::Alternatives);
}

#[test]
fn overlay_session_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<OverlaySession>();
}

// ---------------------------------------------------------------------------
// DB-backed session tests (default features)
// ---------------------------------------------------------------------------

#[cfg(feature = "db")]
mod db_tests {
    use super::*;
    use crate::data::db::DictionaryDatabase;
    use crate::data::models::DictionaryEntry;

    fn test_db(name: &str) -> DictionaryDatabase {
        let dir = std::env::temp_dir().join(format!(
            "ijd_session_{}_{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        DictionaryDatabase::open(dir.join("d.db")).unwrap()
    }

    fn bare_entry(kanji: &str, reading: &str, definitions: &str, dictionary_id: i64) -> DictionaryEntry {
        DictionaryEntry::new(
            kanji.to_string(),
            reading.to_string(),
            definitions.to_string(),
            "v1".to_string(),
            0,
            dictionary_id,
        )
    }

    fn deinflector() -> Deinflector {
        Deinflector::from_json_str(
            r#"{"past":[{"kanaIn":"た","kanaOut":"る","rulesIn":[],"rulesOut":["v1"]}]}"#,
        )
        .unwrap()
    }

    #[test]
    fn lookup_now_resolves_deinflection_kanji_pass_and_caches_negative_results() {
        let db = test_db("now");
        let jm = db.insert_dictionary("JMdict", 0).unwrap();
        let kd = db.insert_dictionary("KANJIDIC", 1).unwrap();
        db.insert_entries(&[
            bare_entry("食べる", "たべる", r#"["to eat"]"#, jm),
            bare_entry("日本語", "にほんご", r#"["Japanese language"]"#, jm),
        ])
        .unwrap();
        let mut kanji_ni = bare_entry("日", "にち", r#"["day"]"#, kd);
        kanji_ni.onyomi = Some("ニチ".to_string());
        kanji_ni.kunyomi = Some("ひ".to_string());
        db.insert_entries(&[kanji_ni]).unwrap();

        let mut s = session_with_lines(vec![
            line("食べた", vec![bbox(0, 0, 10, 10), bbox(10, 0, 20, 10), bbox(20, 0, 30, 10)]),
            line("日本語", vec![bbox(0, 20, 10, 30), bbox(10, 20, 20, 30), bbox(20, 20, 30, 30)]),
        ]);
        let deinf = deinflector();
        assert!(s.lookup_now(0, 0, &db, &deinf).is_empty());
        let snapshot = s.current_lookup.as_ref().expect("lookup");
        assert_eq!(snapshot.max_len, 3);
        assert_eq!(snapshot.word, "食べた");
        assert_eq!(snapshot.entries[0].term, "食べる");
        let chain = snapshot.entries[0].deinflection.as_ref().expect("chain");
        assert_eq!(chain.surface, "食べた");
        assert_eq!(chain.steps, vec!["past"]);
        assert_eq!(s.selection_len, 3);
        assert_eq!(s.highlights, vec![(0, 0), (0, 1), (0, 2)]);
        assert_eq!(s.lookup_cache_len(), 1);

        // Cache hit on revisit: no worker effect.
        assert!(s.tap_glyph(0, 0).is_empty());
        assert_eq!(s.lookup_state, LookupState::Ready);

        // Kanji second pass appends KANJIDIC 日 after 日本語.
        s.lookup_now(1, 0, &db, &deinf);
        let terms: Vec<&str> = s
            .current_lookup
            .as_ref()
            .unwrap()
            .entries
            .iter()
            .map(|e| e.term.as_str())
            .collect();
        assert_eq!(terms, vec!["日本語", "日"]);

        // No match caches a negative outcome.
        let _ = s.lookup_now(0, 2, &db, &deinf);
        let before = s.lookup_cache_len();
        s.tap_glyph(0, 2);
        assert!(s.lookup_state == LookupState::Empty);
        assert_eq!(s.lookup_cache_len(), before);
        assert!(s.current_lookup.as_ref().unwrap().entries.is_empty());
    }

    #[test]
    fn lookup_now_splices_redirect_targets_with_redirect_chain() {
        const PURE_SINGLE: &str = r#"[{"content": {"content": ["⟶", {"content": "あかん", "href": "?query=あかん&wildcards=off", "lang": "ja", "tag": "a"}], "style": {"fontSize": "130%"}, "tag": "span"}, "type": "structured-content"}]"#;
        let db = test_db("redirect");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[
            bare_entry("あかーん", "あかーん", PURE_SINGLE, did),
            bare_entry("あかん", "あかん", r#"["to not do"]"#, did),
        ])
        .unwrap();
        let mut s = session_with_lines(vec![line(
            "あかーん",
            vec![bbox(0, 0, 10, 10), bbox(10, 0, 20, 10), bbox(20, 0, 30, 10), bbox(30, 0, 40, 10)],
        )]);
        let deinf = Deinflector::empty();
        s.lookup_now(0, 0, &db, &deinf);
        let entries = &s.current_lookup.as_ref().unwrap().entries;
        let terms: Vec<&str> = entries.iter().map(|e| e.term.as_str()).collect();
        assert_eq!(terms, vec!["あかーん", "あかん"]);
        let target = entries.iter().find(|e| e.term == "あかん").unwrap();
        let chain = target.deinflection.as_ref().expect("redirect chain");
        assert_eq!(chain.surface, "あかーん");
        assert_eq!(chain.steps, vec!["redirect"]);
    }

    #[test]
    fn bookmark_candidate_stamp_and_toggle_effects_with_cache_invalidation() {
        let db = test_db("bookmark");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[bare_entry("食べる", "たべる", r#"["to eat"]"#, did)])
            .unwrap();
        let mut s = session_with_lines(vec![line(
            "食べる",
            vec![bbox(0, 0, 10, 10), bbox(10, 0, 20, 10), bbox(20, 0, 30, 10)],
        )]);
        let deinf = Deinflector::empty();
        s.lookup_now(0, 0, &db, &deinf);
        let entry = &s.current_lookup.as_ref().unwrap().entries[0];
        let candidate = entry.bookmark.clone().expect("bookmark candidate");
        assert_eq!(candidate.kanji, "食べる");
        assert_eq!(candidate.reading, "たべる");
        assert_eq!(candidate.dictionary_name, "JMdict");
        assert_eq!(candidate.definitions_text, "to eat");
        assert!(!entry.bookmark_saved);

        // Session toggle updates the snapshot, clears cache and emits effects.
        let effects = s.toggle_bookmark_effects("食べる");
        assert_eq!(
            effects,
            vec![
                Effect::PersistBookmark {
                    candidate: candidate.clone(),
                    saved: true
                },
                Effect::Toast {
                    text: "Bookmarked 食べる".to_string()
                },
            ]
        );
        assert!(s.current_lookup.as_ref().unwrap().entries[0].bookmark_saved);
        assert_eq!(s.lookup_cache_len(), 0);
        assert!(s.view_snapshot().lookup.unwrap().bookmarked);

        // The host persists; a fresh lookup stamps saved state from the DB.
        let saved = crate::data::bookmarks::toggle_bookmark(&db, &candidate).unwrap();
        assert!(saved);
        s.lookup_now(0, 0, &db, &deinf);
        assert!(s.current_lookup.as_ref().unwrap().entries[0].bookmark_saved);

        // Unknown term yields the failure toast only.
        assert_eq!(
            s.toggle_bookmark_effects("存在しない"),
            vec![Effect::Toast {
                text: "Cannot bookmark 存在しない".to_string()
            }]
        );
    }
}

#[test]
fn neighbor_snapshot_order_is_stable_across_anchor_changes() {
    let mut s = session_with_lines(vec![
        line("あい", vec![bbox(0, 0, 10, 10), bbox(10, 0, 20, 10)]),
        line("うえ", vec![bbox(0, 20, 10, 30), bbox(10, 20, 20, 30)]),
        line("おか", vec![bbox(0, 40, 10, 50), bbox(10, 40, 20, 50)]),
    ]);
    s.set_cursor(0, 1);
    let first = s.view_snapshot().neighbors.expect("neighbors");
    assert_eq!(
        first.lines.iter().map(|l| l.line).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(first.selected_line, 0);
    assert_eq!(first.selected_char, 1);

    s.tap_glyph(2, 0);
    let after = s.view_snapshot().neighbors.expect("neighbors");
    assert_eq!(
        after.lines.iter().map(|l| l.line).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(after.selected_line, 2);
    assert_eq!(after.selected_char, 0);
}
