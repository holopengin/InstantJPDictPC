//! Database-bound dictionary lookup.
//!
//! The pure query preparation, row grouping, and formatting stages live in the
//! ungated [`crate::lookup_core`] module. This file owns the single shared
//! database-bound chain: SQLite query, enabled-dictionary filter, bounded
//! redirect BFS, per-kanji second pass, bookmark-saved stamping, manual-entry
//! lookup, and the English gloss search entry point.

use std::collections::{HashMap, HashSet};

use crate::data::db::DictionaryDatabase;
use crate::data::models::DictionaryEntry;
use crate::models::{DeinflectionChain, FormattedEntry, TermMatch};
use crate::util::deinflector::Deinflector;

use crate::lookup_core::{expand_max_len, prepare_search_candidates as prepare_candidates};
pub use crate::lookup_core::{
    following_text, format_dictionary_results, matched_term_at, process_results, LookupOutcome,
};
pub use crate::manual_lookup::input_scope;

/// Legacy tuple-shaped facade retained for the desktop overlay module's
/// existing call sites. The algorithm and candidate records live in
/// [`crate::lookup_core`]; this only adapts the owned result.
pub fn prepare_search_candidates(
    following_text: &str,
    deinflector: &Deinflector,
) -> (
    HashSet<String>,
    Vec<(
        usize,
        Vec<(String, Option<Vec<String>>, Option<DeinflectionChain>)>,
    )>,
) {
    let prepared = prepare_candidates(following_text, deinflector);
    let by_length = prepared
        .by_length
        .into_iter()
        .map(|group| {
            (
                group.length,
                group
                    .candidates
                    .into_iter()
                    .map(|candidate| (candidate.term, candidate.required_types, candidate.chain))
                    .collect(),
            )
        })
        .collect();
    (prepared.terms, by_length)
}

fn stamp_bookmark_state(db: &DictionaryDatabase, entries: &mut [FormattedEntry]) {
    for entry in entries {
        if let Some(candidate) = &entry.bookmark {
            entry.bookmark_saved =
                crate::data::bookmarks::is_bookmarked(db, &candidate.key()).unwrap_or(false);
        } else {
            entry.bookmark_saved = false;
        }
    }
}

fn lookup_term_inner(
    active_all_chars: &[String],
    global_idx: usize,
    following_text: &str,
    db: &DictionaryDatabase,
    deinflector: &Deinflector,
    include_kanji_pass: bool,
) -> Option<LookupOutcome> {
    if following_text.is_empty() || global_idx > active_all_chars.len() {
        return None;
    }

    let prepared = prepare_candidates(following_text, deinflector);
    if prepared.terms.is_empty() {
        return None;
    }

    let all_terms: Vec<String> = prepared.terms.iter().cloned().collect();
    let db_results = db.find_by_texts(&all_terms).unwrap_or_default();
    let dict_names = db.dictionary_names().unwrap_or_default();
    let processed = process_results(&db_results, &prepared, following_text);

    // The highlight includes placeholder cells removed from following_text.
    let max_len = expand_max_len(active_all_chars, global_idx, processed.max_len);
    if processed.matches.is_empty() {
        return None;
    }

    // ── Redirect pass (#65): resolve pointer-only rows breadth-first. The
    // visited set and hop cap make cycles and redirect graphs finite.
    let mut redirect_via: HashMap<String, String> = HashMap::new();
    let mut resolved_by_term: HashMap<String, TermMatch> = HashMap::new();
    let mut children_of: HashMap<String, Vec<String>> = HashMap::new();
    {
        let mut visited: HashSet<String> = processed
            .matches
            .iter()
            .map(|term| term.term.clone())
            .collect();
        let mut queue: std::collections::VecDeque<TermMatch> =
            processed.matches.iter().cloned().collect();
        let mut hops = 0;
        while !queue.is_empty() && hops < 3 {
            for _ in 0..queue.len() {
                let Some(term_match) = queue.pop_front() else {
                    break;
                };
                for entry in &term_match.entries {
                    for target in
                        crate::definition_format::extract_redirect_targets(&entry.definitions, 3)
                    {
                        if !visited.insert(target.clone()) {
                            continue;
                        }
                        let target_results =
                            db.find_by_texts(&[target.clone()]).unwrap_or_default();
                        if target_results.is_empty() {
                            continue;
                        }
                        let mut seen = HashSet::new();
                        let entries: Vec<DictionaryEntry> = target_results
                            .into_iter()
                            .filter(|entry| seen.insert(entry.id))
                            .collect();
                        redirect_via.insert(target.clone(), term_match.term.clone());
                        let resolved = TermMatch {
                            term: target.clone(),
                            entries,
                            chain: None,
                        };
                        resolved_by_term.insert(target.clone(), resolved.clone());
                        children_of
                            .entry(term_match.term.clone())
                            .or_default()
                            .push(target.clone());
                        queue.push_back(resolved);
                    }
                }
            }
            hops += 1;
        }
    }

    fn emit(
        term: &str,
        originals: &[TermMatch],
        resolved: &HashMap<String, TermMatch>,
        children: &HashMap<String, Vec<String>>,
        out: &mut Vec<TermMatch>,
    ) {
        if let Some(term_match) = originals.iter().find(|item| item.term == term) {
            out.push(term_match.clone());
        } else if let Some(term_match) = resolved.get(term) {
            out.push(term_match.clone());
        }
        if let Some(child_terms) = children.get(term) {
            for child in child_terms {
                emit(child, originals, resolved, children, out);
            }
        }
    }

    let mut resolved_matches = Vec::new();
    for term_match in &processed.matches {
        emit(
            &term_match.term,
            &processed.matches,
            &resolved_by_term,
            &children_of,
            &mut resolved_matches,
        );
    }

    let mut formatted = format_dictionary_results(&resolved_matches, &dict_names);
    for entry in &mut formatted {
        if entry.deinflection.is_none() {
            if let Some(via) = redirect_via.get(&entry.term) {
                entry.deinflection = Some(DeinflectionChain {
                    surface: via.clone(),
                    steps: vec!["redirect".to_string()],
                });
            }
        }
    }

    if include_kanji_pass {
        // ── Second pass: look up each individual kanji in the matched term ──
        let matched_term = matched_term_at(active_all_chars, global_idx, max_len);
        let mut append_kanji: Vec<FormattedEntry> = Vec::new();
        for ch in matched_term.chars() {
            if !('\u{4E00}'..='\u{9FFF}').contains(&ch)
                && !('\u{3400}'..='\u{4DBF}').contains(&ch)
            {
                continue;
            }
            let kanji_str = ch.to_string();
            if formatted.iter().any(|entry| entry.term == kanji_str)
                || append_kanji.iter().any(|entry| entry.term == kanji_str)
            {
                continue;
            }
            let kanji_only: Vec<DictionaryEntry> = db
                .find_by_texts(&[kanji_str.clone()])
                .unwrap_or_default()
                .into_iter()
                .filter(|entry| entry.onyomi.is_some() || entry.kunyomi.is_some())
                .collect();
            if kanji_only.is_empty() {
                continue;
            }
            let formatted_kanji = format_dictionary_results(
                &[TermMatch {
                    term: kanji_str.clone(),
                    entries: kanji_only,
                    chain: None,
                }],
                &dict_names,
            );
            append_kanji.extend(formatted_kanji);
        }
        if !append_kanji.is_empty() {
            formatted.extend(append_kanji);
        }
    }

    stamp_bookmark_state(db, &mut formatted);
    Some(LookupOutcome {
        matches: formatted,
        max_len,
    })
}

/// Look up an already-extracted `following_text`, returning `None` for an empty
/// query or a search with no matches. This is the original tap-path entry
/// point without the per-kanji second pass; see [`lookup_term_with_kanji`].
pub fn lookup_term(
    active_all_chars: &[String],
    global_idx: usize,
    following_text: &str,
    db: &DictionaryDatabase,
    deinflector: &Deinflector,
) -> Option<LookupOutcome> {
    lookup_term_inner(
        active_all_chars,
        global_idx,
        following_text,
        db,
        deinflector,
        false,
    )
}

/// The full tap-path lookup including the per-kanji second pass: each CJK
/// ideograph in the matched term is looked up and any kanji-entry rows
/// (onyomi/kunyomi present) are appended after the first-pass entries.
pub fn lookup_term_with_kanji(
    active_all_chars: &[String],
    global_idx: usize,
    following_text: &str,
    db: &DictionaryDatabase,
    deinflector: &Deinflector,
) -> Option<LookupOutcome> {
    lookup_term_inner(
        active_all_chars,
        global_idx,
        following_text,
        db,
        deinflector,
        true,
    )
}

fn lookup_scope(
    scope: &str,
    db: &DictionaryDatabase,
    deinflector: &Deinflector,
) -> Option<LookupOutcome> {
    if scope.is_empty() {
        return None;
    }
    let chars: Vec<String> = scope.chars().map(|c| c.to_string()).collect();
    let following = following_text(&chars, 0);
    lookup_term_with_kanji(&chars, 0, &following, db, deinflector)
}

/// Manual JP→EN lookup (#89): the user's text becomes the same 20-character
/// window a tap slices, then runs the identical shared chain (including
/// deinflection, redirects and the per-kanji second pass). U+3000 blanks are
/// filtered once and `max_len` uses the same expansion as the tap path.
pub fn lookup_text(
    db: &DictionaryDatabase,
    deinflector: &Deinflector,
    text: &str,
) -> Option<LookupOutcome> {
    let scope = input_scope(text);
    if scope.is_empty() {
        return None;
    }
    lookup_scope(&scope, db, deinflector)
}

/// Manual Japanese-mode lookup (#108 follow-up): Japanese input runs
/// [`lookup_text`]; ASCII is converted from romaji first. If the primary
/// query only matched a prefix, hiragana katakana spellings are tried in order
/// (so `tesuto` reaches テスト and `biiru` reaches ビール).
pub fn lookup_japanese_text(
    db: &DictionaryDatabase,
    deinflector: &Deinflector,
    text: &str,
) -> Option<LookupOutcome> {
    let primary = crate::manual_lookup::primary_query(text)?;
    let primary_scope = input_scope(&primary);
    let primary_len = primary_scope.chars().count();
    let primary_result = lookup_scope(&primary_scope, db, deinflector);
    if let Some(result) = &primary_result {
        if result.max_len >= primary_len {
            return primary_result;
        }
    }

    let mut best_matches = primary_result
        .as_ref()
        .map(|result| result.matches.clone())
        .unwrap_or_default();
    let mut best_length = primary_result.as_ref().map(|r| r.max_len).unwrap_or(0);

    for variant in crate::manual_lookup::katakana_fallbacks(&primary) {
        let scope = input_scope(&variant);
        if scope.is_empty() {
            continue;
        }
        let scope_len = scope.chars().count();
        let Some(result) = lookup_scope(&scope, db, deinflector) else {
            continue;
        };
        if result.max_len > best_length {
            best_length = result.max_len;
            best_matches = result.matches;
        }
        if best_length >= scope_len {
            return Some(LookupOutcome {
                matches: best_matches,
                max_len: best_length,
            });
        }
    }

    if best_matches.is_empty() {
        None
    } else {
        Some(LookupOutcome {
            matches: best_matches,
            max_len: best_length,
        })
    }
}

/// EN→JP gloss search returning the same formatted card model as a term
/// lookup. Ranked rows are grouped by `(dictionary, headword)` so a
/// multi-reading word renders as one card while different dictionaries keep
/// their own blocks. Bookmark saved state is stamped against the shared DB.
pub fn search_definitions(
    db: &DictionaryDatabase,
    query: &str,
    limit: usize,
) -> anyhow::Result<Vec<FormattedEntry>> {
    let ranked = crate::data::gloss::search_definitions(db, query, limit)?;
    if ranked.is_empty() {
        return Ok(Vec::new());
    }
    let dict_names = db.dictionary_names()?;

    let mut grouped: Vec<((i64, String), Vec<DictionaryEntry>)> = Vec::new();
    for entry in ranked {
        let headword = if entry.kanji.is_empty() {
            entry.reading.clone()
        } else {
            entry.kanji.clone()
        };
        let key = (entry.dictionary_id, headword);
        match grouped.iter_mut().find(|(existing, _)| *existing == key) {
            Some((_, entries)) => entries.push(entry),
            None => grouped.push((key, vec![entry])),
        }
    }

    let matches: Vec<TermMatch> = grouped
        .into_iter()
        .map(|((_dictionary_id, headword), entries)| TermMatch {
            term: headword,
            entries,
            chain: None,
        })
        .collect();
    let mut formatted = format_dictionary_results(&matches, &dict_names);
    stamp_bookmark_state(db, &mut formatted);
    Ok(formatted)
}

/// Convenience manual EN→JP lookup with the standard result cap.
pub fn lookup_definition_text(
    db: &DictionaryDatabase,
    query: &str,
) -> anyhow::Result<Vec<FormattedEntry>> {
    search_definitions(db, query, crate::data::gloss::RESULT_LIMIT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manual_lookup;

    fn test_db(name: &str) -> DictionaryDatabase {
        let dir = std::env::temp_dir().join(format!(
            "ijd_lookup_{}_{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        DictionaryDatabase::open(dir.join("d.db")).unwrap()
    }

    fn entry(
        kanji: &str,
        reading: &str,
        rules: &str,
        definitions: &str,
        dictionary_id: i64,
        onyomi: Option<&str>,
        kunyomi: Option<&str>,
    ) -> DictionaryEntry {
        DictionaryEntry {
            id: 0,
            kanji: kanji.to_string(),
            reading: reading.to_string(),
            definitions: definitions.to_string(),
            rules: rules.to_string(),
            popularity: 0,
            dictionary_id,
            onyomi: onyomi.map(str::to_string),
            kunyomi: kunyomi.map(str::to_string),
            jlpt: None,
        }
    }

    fn test_deinflector() -> Deinflector {
        Deinflector::from_json_str(
            r#"{
              "past": [{"kanaIn": "た", "kanaOut": "る", "rulesIn": [], "rulesOut": ["v1"]}]
            }"#,
        )
        .unwrap()
    }

    fn bare_entry(
        kanji: &str,
        reading: &str,
        definitions: &str,
        dictionary_id: i64,
    ) -> DictionaryEntry {
        entry(kanji, reading, "v1", definitions, dictionary_id, None, None)
    }

    /// The bound lookup crosses a worker thread with its database, deinflector,
    /// and owned output. This is the integration pin for the ungated seam.
    #[test]
    fn lookup_term_runs_on_a_worker_thread() {
        let db = test_db("send");
        let dictionary_id = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[bare_entry("食べる", "たべる", r#"["to eat"]"#, dictionary_id)])
            .unwrap();

        let active = ["食", "べ", "る"]
            .iter()
            .map(|character| character.to_string())
            .collect::<Vec<_>>();
        let following = following_text(&active, 0);
        let outcome = std::thread::spawn(move || {
            lookup_term(&active, 0, &following, &db, &Deinflector::empty())
        })
        .join()
        .expect("worker")
        .expect("outcome");

        assert!(outcome.max_len >= 1);
        assert!(format!("{:?}", outcome.matches).contains("食べる"));
    }

    // —— manual lookup (ported from ManualLookupPipelineTest.kt) ——————

    #[test]
    fn lookup_text_resolves_a_word_through_the_shared_chain() {
        let db = test_db("manual_word");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[bare_entry("食べる", "たべる", r#"["to eat"]"#, did)])
            .unwrap();
        let out = lookup_text(&db, &Deinflector::empty(), "食べる").expect("match");
        assert_eq!(
            out.matches.iter().map(|e| e.term.as_str()).collect::<Vec<_>>(),
            vec!["食べる"]
        );
        assert_eq!(out.matches[0].dictionary_name.as_deref(), Some("JMdict"));
    }

    #[test]
    fn lookup_text_deinflects_exactly_like_the_tap_path_would() {
        let db = test_db("manual_deinflect");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[bare_entry("食べる", "たべる", r#"["to eat"]"#, did)])
            .unwrap();
        let deinflector = test_deinflector();
        let out = lookup_text(&db, &deinflector, "食べた").expect("match");
        let hit = out.matches.iter().find(|e| e.term == "食べる").expect("食べる");
        let chain = hit.deinflection.as_ref().expect("chain");
        assert_eq!(chain.steps, vec!["past"]);
        assert_eq!(chain.surface, "食べた");
        assert!(out.matches.iter().all(|e| e.term != "食べた"));
    }

    #[test]
    fn lookup_text_searches_the_longest_match_starting_at_the_first_character() {
        let db = test_db("manual_longest");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[bare_entry("食べる", "たべる", r#"["to eat"]"#, did)])
            .unwrap();
        let out = lookup_text(&db, &Deinflector::empty(), "食べる。").expect("match");
        assert_eq!(
            out.matches.iter().map(|e| e.term.as_str()).collect::<Vec<_>>(),
            vec!["食べる"]
        );
    }

    #[test]
    fn lookup_text_appends_the_per_kanji_second_pass() {
        let db = test_db("manual_kanji");
        let jm = db.insert_dictionary("JMdict", 0).unwrap();
        let kd = db.insert_dictionary("KANJIDIC", 1).unwrap();
        db.insert_entries(&[
            entry("食", "たべる", "v1", r#"["eat"]"#, jm, None, None),
            entry(
                "食",
                "ショク",
                "",
                r#"["eat","food"]"#,
                kd,
                Some("ショク"),
                Some("たべる"),
            ),
        ])
        .unwrap();
        let out = lookup_text(&db, &Deinflector::empty(), "食").expect("match");
        assert!(out
            .matches
            .iter()
            .any(|e| e.dictionary_name.as_deref() == Some("KANJIDIC")));
    }

    #[test]
    fn kanji_second_pass_also_appends_for_a_longer_term() {
        let db = test_db("kanji_pass_longer");
        let jm = db.insert_dictionary("JMdict", 0).unwrap();
        let kd = db.insert_dictionary("KANJIDIC", 1).unwrap();
        db.insert_entries(&[
            bare_entry("日本語", "にほんご", r#"["Japanese language"]"#, jm),
            entry(
                "日",
                "にち",
                "",
                r#"["day"]"#,
                kd,
                Some("ニチ"),
                Some("ひ"),
            ),
        ])
        .unwrap();
        let out = lookup_text(&db, &Deinflector::empty(), "日本語").expect("match");
        let terms: Vec<&str> = out.matches.iter().map(|e| e.term.as_str()).collect();
        assert_eq!(terms, vec!["日本語", "日"]);
        assert_eq!(out.matches[1].dictionary_name.as_deref(), Some("KANJIDIC"));
    }

    #[test]
    fn lookup_definition_text_searches_glosses_and_returns_the_standard_card() {
        let db = test_db("manual_definition");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries_with_gloss(
            &[bare_entry("食べる", "たべる", r#"["to eat"]"#, did)],
            true,
        )
        .unwrap();
        let out = lookup_definition_text(&db, "eat").unwrap();
        assert_eq!(
            out.iter().map(|e| e.term.as_str()).collect::<Vec<_>>(),
            vec!["食べる"]
        );
        assert_eq!(out[0].dictionary_name.as_deref(), Some("JMdict"));
    }

    #[test]
    fn definition_results_render_in_ranked_order() {
        let db = test_db("definition_ranked");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries_with_gloss(
            &[
                bare_entry(
                    "立てる",
                    "たてる",
                    r#"["to stand","to set up","to erect","to plant"]"#,
                    did,
                ),
                bare_entry("植物", "しょくぶつ", r#"["plant","vegetation"]"#, did),
            ],
            true,
        )
        .unwrap();
        let out = lookup_definition_text(&db, "plant").unwrap();
        assert_eq!(
            out.iter().map(|e| e.term.as_str()).collect::<Vec<_>>(),
            vec!["植物", "立てる"]
        );
    }

    #[test]
    fn definition_lookup_ignores_matches_only_in_json_markup() {
        let db = test_db("definition_markup");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries_with_gloss(
            &[
                bare_entry(
                    "日本語",
                    "にほんご",
                    r#"[{"tag":"span","content":"日本語"}]"#,
                    did,
                ),
                bare_entry("スパン", "スパン", r#"["span"]"#, did),
            ],
            true,
        )
        .unwrap();
        let out = lookup_definition_text(&db, "span").unwrap();
        assert_eq!(
            out.iter().map(|e| e.term.as_str()).collect::<Vec<_>>(),
            vec!["スパン"]
        );
    }

    #[test]
    fn romaji_uses_the_same_kana_chain_rather_than_a_second_search() {
        let db = test_db("manual_romaji");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[bare_entry("猫", "ねこ", r#"["cat"]"#, did)])
            .unwrap();
        let kana = lookup_text(&db, &Deinflector::empty(), "ねこ").expect("kana");
        let romaji =
            lookup_japanese_text(&db, &Deinflector::empty(), "neko").expect("romaji");
        assert!(!kana.matches.is_empty());
        assert_eq!(
            kana.matches.iter().map(|e| e.term.clone()).collect::<Vec<_>>(),
            romaji.matches.iter().map(|e| e.term.clone()).collect::<Vec<_>>()
        );
        assert_eq!(
            format!("{:?}", kana.matches.iter().map(|e| &e.reading_groups).collect::<Vec<_>>()),
            format!("{:?}", romaji.matches.iter().map(|e| &e.reading_groups).collect::<Vec<_>>())
        );
    }

    #[test]
    fn a_katakana_loanword_resolves_from_romaji_through_the_hiragana_fallback() {
        let db = test_db("manual_katakana");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[
            bare_entry("手", "て", r#"["hand"]"#, did),
            bare_entry("テスト", "テスト", r#"["test"]"#, did),
        ])
        .unwrap();
        let out = lookup_japanese_text(&db, &Deinflector::empty(), "tesuto").expect("match");
        assert_eq!(out.matches[0].term, "テスト");
    }

    #[test]
    fn a_long_vowel_loanword_resolves_through_the_second_katakana_variant() {
        let db = test_db("manual_longvowel");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[
            bare_entry("美", "び", r#"["beauty"]"#, did),
            bare_entry("ビール", "ビール", r#"["beer"]"#, did),
        ])
        .unwrap();
        let out = lookup_japanese_text(&db, &Deinflector::empty(), "biiru").expect("match");
        assert_eq!(out.matches[0].term, "ビール");
    }

    #[test]
    fn lookup_text_blank_input_is_empty() {
        let db = test_db("manual_blank");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[bare_entry("食べる", "たべる", r#"["to eat"]"#, did)])
            .unwrap();
        assert!(lookup_text(&db, &Deinflector::empty(), "   ").is_none());
        assert!(lookup_text(&db, &Deinflector::empty(), "").is_none());
    }

    #[test]
    fn the_tap_path_is_the_same_chain_from_a_window() {
        use crate::models::{BoundingBox, LineResult};
        use crate::overlay_state::OcrOverlayState;

        let db = test_db("manual_tap_parity");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[bare_entry("食べる", "たべる", r#"["to eat"]"#, did)])
            .unwrap();
        let mut state = OcrOverlayState::new(1024.0, 768.0);
        state.active_line_results = vec![Some(LineResult {
            text: "食べる".into(),
            char_boxes: (0..3)
                .map(|i| BoundingBox::new(100 + i * 32, 100, 32, 32, 1.0))
                .collect(),
            alternatives: "食べる".chars().map(|c| vec![(c, 1.0)]).collect(),
            ..Default::default()
        })];
        state.update_global_data();
        let tap = state
            .lookup(0, 0, &db, &Deinflector::empty())
            .expect("tap match");
        let manual = lookup_text(&db, &Deinflector::empty(), "食べる").expect("manual match");
        assert_eq!(
            tap.matches.iter().map(|e| e.term.clone()).collect::<Vec<_>>(),
            manual.matches.iter().map(|e| e.term.clone()).collect::<Vec<_>>()
        );
        assert_eq!(tap.max_len, 3);
    }

    #[test]
    fn the_input_scope_mirrors_the_taps_twenty_character_window() {
        assert_eq!(manual_lookup::input_scope("食べる"), "食べる");
        assert_eq!(manual_lookup::input_scope("  食べる"), "食べる");
        assert_eq!(manual_lookup::input_scope("   "), "");
        let twenty_one = "あ".repeat(21);
        let scope = manual_lookup::input_scope(&twenty_one);
        assert_eq!(scope.chars().count(), manual_lookup::LOOKUP_WINDOW);
        assert_eq!(scope, "あ".repeat(20));
    }

    #[test]
    fn bookmark_candidate_and_saved_state_are_stamped_by_lookup() {
        let db = test_db("bookmark_stamp");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[bare_entry("食べる", "たべる", r#"["to eat"]"#, did)])
            .unwrap();
        let out = lookup_text(&db, &Deinflector::empty(), "食べる").expect("match");
        let entry = &out.matches[0];
        let candidate = entry.bookmark.as_ref().expect("bookmark candidate");
        assert_eq!(candidate.kanji, "食べる");
        assert_eq!(candidate.reading, "たべる");
        assert_eq!(candidate.dictionary_name, "JMdict");
        assert_eq!(candidate.definitions_text, "to eat");
        assert!(!entry.bookmark_saved);

        assert!(crate::data::bookmarks::toggle_bookmark(&db, candidate).unwrap());
        let saved = lookup_text(&db, &Deinflector::empty(), "食べる").expect("match");
        assert!(saved.matches[0].bookmark_saved);
    }

    #[test]
    fn u3000_blanks_are_filtered_and_highlight_expands_consistently() {
        let db = test_db("u3000");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[bare_entry("食べる", "たべる", r#"["to eat"]"#, did)])
            .unwrap();
        let active: Vec<String> = ["食", "\u{3000}", "べ", "る"]
            .iter()
            .map(|c| c.to_string())
            .collect();
        let following = following_text(&active, 0);
        assert_eq!(following, "食べる");
        let out = lookup_term_with_kanji(&active, 0, &following, &db, &Deinflector::empty())
            .expect("match");
        assert_eq!(out.max_len, 4, "expanded length covers the filtered blank");
        assert_eq!(out.matches[0].term, "食べる");
        // Manual path applies the same U+3000 rule to typed text.
        let manual = lookup_text(&db, &Deinflector::empty(), "食\u{3000}べる").expect("match");
        assert_eq!(manual.max_len, 4);
        assert_eq!(manual.matches[0].term, "食べる");
    }

    #[test]
    fn bookmark_candidate_is_absent_without_a_dictionary_display_name() {
        let row = DictionaryEntry::new(
            "食べる".into(),
            "たべる".into(),
            r#"["to eat"]"#.into(),
            String::new(),
            0,
            7,
        );
        let matches = vec![TermMatch {
            term: "食べる".into(),
            entries: vec![row],
            chain: None,
        }];
        let names = HashMap::new();
        let formatted = format_dictionary_results(&matches, &names);
        assert!(formatted[0].bookmark.is_none());
        assert!(!formatted[0].bookmark_saved);
    }
}
