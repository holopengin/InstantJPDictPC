//! English-to-Japanese gloss indexing and ranking (#108).
//!
//! The stored `dictionary.definitions` JSON remains the source of truth;
//! `dictionary_gloss` holds one plain-text row per entry and
//! `dictionary_gloss_fts` is its FTS5 index. This module owns the ranking
//! ported from Android's `DefinitionSearch.kt` plus the index backfill
//! (`GlossIndexer.kt`). The same implementation serves the desktop app and
//! Android.

use anyhow::Result;

use crate::data::db::DictionaryDatabase;
use crate::data::models::DictionaryEntry;

/// Rows fetched from SQLite per query. A common English word can match
/// thousands of entries; ordering the scan by dictionary priority and
/// popularity keeps the useful candidates inside this cap.
pub const CANDIDATE_LIMIT: usize = 2_000;

/// Cards rendered for one query.
pub const RESULT_LIMIT: usize = 50;

/// Below this many hits, the slower key-stripping scan is worth running.
pub const FALLBACK_MIN_RESULTS: usize = 3;

/// Longest literal query accepted by the manual screen.
pub const QUERY_MAX: usize = 64;

/// How many candidates get the accurate, plain-text ranking. The cheap pass
/// runs over every row the SQL scan returned; only this many proceed to the
/// definition walker.
pub const ACCURATE_LIMIT: usize = 256;

/// Backfill batch size for the gloss index.
const INDEX_BATCH: i64 = 4_000;

/// Trim, case-fold, collapse whitespace, and cap the literal query.
pub fn normalize_query(text: &str) -> Option<String> {
    let collapsed = text.trim().to_lowercase();
    let query: String = collapsed.split_whitespace().collect::<Vec<_>>().join(" ");
    let capped: String = query.chars().take(QUERY_MAX).collect();
    if capped.is_empty() {
        None
    } else {
        Some(capped)
    }
}

/// The FTS5 prefix-AND expression for the indexed scan. Each alphanumeric
/// token gets a prefix star, so `plant` matches `plant`/`plants`, and
/// `to eat` requires both tokens. Only `[a-z0-9]` survives, so no FTS operator
/// can leak in from the query box.
pub fn fts_query(text: &str) -> Option<String> {
    let normalized = normalize_query(text)?;
    let tokens: Vec<&str> = normalized
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .take(8)
        .collect();
    if tokens.is_empty() {
        return None;
    }
    Some(
        tokens
            .iter()
            .map(|token| format!("{token}*"))
            .collect::<Vec<_>>()
            .join(" AND "),
    )
}

#[derive(Debug, Clone)]
struct Hit {
    entry: DictionaryEntry,
    exactness: u8,
    sense_index: usize,
    offset_ratio: f64,
}

#[derive(Debug, Clone)]
struct QuickHit {
    entry: DictionaryEntry,
    exactness: u8,
    offset_ratio: f64,
}

fn is_whole_word(text: &str, start: usize, length: usize) -> bool {
    let before = text[..start].chars().next_back();
    let after = text[start + length..].chars().next();
    before.map_or(true, |c| !c.is_alphanumeric()) && after.map_or(true, |c| !c.is_alphanumeric())
}

fn quick_hit(entry: &DictionaryEntry, needle: &str) -> Option<QuickHit> {
    let raw = entry
        .definitions
        .to_lowercase()
        .replace("\\n", " ")
        .replace("\\t", " ");
    let index = raw.find(needle)?;
    let exactness = if raw.contains(&format!("\"{needle}\"")) {
        3
    } else if is_whole_word(&raw, index, needle.len()) {
        2
    } else {
        1
    };
    Some(QuickHit {
        entry: entry.clone(),
        exactness,
        offset_ratio: index as f64 / raw.len().max(1) as f64,
    })
}

fn hit(entry: &DictionaryEntry, normalized_query: &str) -> Option<Hit> {
    let plain = crate::definition_format::plain_text(&entry.definitions);
    if plain.is_empty() {
        return None;
    }
    let lower = plain.to_lowercase();
    let index = lower.find(normalized_query)?;
    let sense_index = lower[..index].matches('\n').count();
    let exactness = if plain
        .lines()
        .any(|line| line.trim().to_lowercase() == normalized_query)
    {
        3
    } else if is_whole_word(&lower, index, normalized_query.len()) {
        2
    } else {
        1
    };
    Some(Hit {
        entry: entry.clone(),
        exactness,
        sense_index,
        offset_ratio: index as f64 / lower.len().max(1) as f64,
    })
}

fn compare_hits(a: &Hit, b: &Hit) -> std::cmp::Ordering {
    b.exactness
        .cmp(&a.exactness)
        .then_with(|| a.sense_index.cmp(&b.sense_index))
        .then_with(|| a.offset_ratio.partial_cmp(&b.offset_ratio).unwrap_or(std::cmp::Ordering::Equal))
        .then_with(|| b.entry.popularity.cmp(&a.entry.popularity))
}

fn compare_quick_hits(a: &QuickHit, b: &QuickHit) -> std::cmp::Ordering {
    b.exactness
        .cmp(&a.exactness)
        .then_with(|| a.offset_ratio.partial_cmp(&b.offset_ratio).unwrap_or(std::cmp::Ordering::Equal))
        .then_with(|| b.entry.popularity.cmp(&a.entry.popularity))
}

fn prefilter(entries: &[DictionaryEntry], needle: &str) -> Vec<DictionaryEntry> {
    if entries.len() <= ACCURATE_LIMIT {
        return entries.to_vec();
    }
    let mut quick: Vec<QuickHit> = entries
        .iter()
        .filter_map(|entry| quick_hit(entry, needle))
        .collect();
    quick.sort_by(compare_quick_hits);
    quick
        .into_iter()
        .take(ACCURATE_LIMIT)
        .map(|hit| hit.entry)
        .collect()
}

/// Rank [entries] by how well their readable definitions match [query],
/// returning the best [limit] rows. Exact gloss matches beat whole-word hits,
/// which beat bare substrings; earlier senses beat later ones; earlier text
/// breaks ties; then popularity.
pub fn rank(entries: &[DictionaryEntry], query: &str, limit: usize) -> Vec<DictionaryEntry> {
    let Some(needle) = normalize_query(query) else {
        return Vec::new();
    };
    if entries.is_empty() || limit == 0 {
        return Vec::new();
    }

    // Vec-based map preserves insertion order like Kotlin's LinkedHashMap.
    let mut best_per_entry: Vec<(String, Hit)> = Vec::new();
    for entry in prefilter(entries, &needle) {
        let Some(hit) = hit(&entry, &needle) else {
            continue;
        };
        let key = if entry.id != 0 {
            format!("id:{}", entry.id)
        } else {
            format!("row:{}\0{}\0{}", entry.kanji, entry.reading, entry.dictionary_id)
        };
        match best_per_entry.iter_mut().find(|(k, _)| *k == key) {
            Some((_, current)) => {
                if compare_hits(&hit, current) == std::cmp::Ordering::Less {
                    *current = hit;
                }
            }
            None => best_per_entry.push((key, hit)),
        }
    }

    let mut hits: Vec<Hit> = best_per_entry.into_iter().map(|(_, hit)| hit).collect();
    hits.sort_by(compare_hits);
    hits.into_iter().take(limit).map(|hit| hit.entry).collect()
}

/// Whether some non-built-in dictionary still needs its gloss rows built.
pub fn gloss_index_pending(db: &DictionaryDatabase) -> Result<bool> {
    db.gloss_index_pending()
}

/// Rebuild the FTS shadow table from `dictionary_gloss`. Triggers normally
/// keep it in sync; this is the explicit backfill/recovery path.
pub fn rebuild_gloss_index(db: &DictionaryDatabase) -> Result<()> {
    db.rebuild_gloss_index()
}

/// Build `dictionary_gloss` rows for every dictionary whose
/// `gloss_indexed` flag is 0 (ignoring built-in dictionaries). Safe to call
/// repeatedly; marks each dictionary indexed only after its rows have
/// landed.
pub fn ensure_gloss_indexed(db: &DictionaryDatabase) -> Result<()> {
    let pending = db.dictionaries_pending_gloss_index()?;
    for dictionary in pending {
        db.delete_glosses_for_dictionary(dictionary.id)?;
        let mut offset = 0i64;
        loop {
            let rows = db.gloss_source_rows(dictionary.id, INDEX_BATCH, offset)?;
            if rows.is_empty() {
                break;
            }
            let plain: Vec<String> = rows
                .iter()
                .map(|(_, definitions)| crate::definition_format::plain_text(definitions))
                .collect();
            let glosses: Vec<(i64, i64, String)> = rows
                .iter()
                .zip(plain)
                .map(|((entry_id, _), text)| (*entry_id, dictionary.id, text))
                .collect();
            db.insert_glosses(&glosses)?;
            offset += rows.len() as i64;
        }
        db.set_dictionary_gloss_indexed(dictionary.id, true)?;
    }
    Ok(())
}

/// Search English glosses and return ranked dictionary rows.
///
/// Uses the indexed FTS table when it is built, forever falling back to the
/// bounded literal scan while the index is pending or when the index produces
/// nothing. If fewer than [`FALLBACK_MIN_RESULTS`] real hits are found, the
/// slower key-stripping scan runs and wins when it finds more.
pub fn search_definitions(
    db: &DictionaryDatabase,
    query: &str,
    limit: usize,
) -> Result<Vec<DictionaryEntry>> {
    let Some(normalized) = normalize_query(query) else {
        return Ok(Vec::new());
    };
    if limit == 0 {
        return Ok(Vec::new());
    }

    let indexing_pending = db.gloss_index_pending().unwrap_or(true);
    let mut used_fts = false;
    let mut candidates = Vec::new();
    if !indexing_pending {
        if let Some(fts) = fts_query(&normalized) {
            let indexed = db.find_by_definition_fts(&fts, CANDIDATE_LIMIT)?;
            if !indexed.is_empty() {
                candidates = indexed;
                used_fts = true;
            }
        }
    }
    if candidates.is_empty() {
        candidates = db.find_by_definition_scan(&normalized, CANDIDATE_LIMIT)?;
    }

    let mut ranked = rank(&candidates, &normalized, limit);
    // A non-empty FTS candidate set that the accurate verifier rejected (e.g.
    // phrase words present in a different order) should still get the plain
    // substring scan before the slower key-stripping fallback.
    if ranked.is_empty() && used_fts {
        let scanned = db.find_by_definition_scan(&normalized, CANDIDATE_LIMIT)?;
        ranked = rank(&scanned, &normalized, limit);
    }
    if ranked.len() < FALLBACK_MIN_RESULTS {
        let fallback_rows = db.find_by_definition_excluding_keys(&normalized, CANDIDATE_LIMIT)?;
        let fallback = rank(&fallback_rows, &normalized, limit);
        if fallback.len() > ranked.len() {
            ranked = fallback;
        }
    }
    Ok(ranked)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(
        id: i64,
        kanji: &str,
        definitions: &str,
        popularity: i32,
        dictionary_id: i64,
    ) -> DictionaryEntry {
        DictionaryEntry {
            id,
            kanji: kanji.to_string(),
            reading: kanji.to_string(),
            definitions: definitions.to_string(),
            rules: String::new(),
            popularity,
            dictionary_id,
            onyomi: None,
            kunyomi: None,
            jlpt: None,
        }
    }

    fn test_db(name: &str) -> DictionaryDatabase {
        let dir = std::env::temp_dir().join(format!(
            "ijd_gloss_{}_{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        DictionaryDatabase::open(dir.join("d.db")).unwrap()
    }

    // —— ranking (ported from DefinitionSearchTest.kt) ————————————

    #[test]
    fn an_exact_gloss_beats_a_whole_word_and_a_whole_word_beats_a_substring() {
        let rows = vec![
            entry(1, "偉い", r#"["great"]"#, 0, 0),
            entry(2, "食べる", r#"["to eat"]"#, 0, 0),
            entry(3, "食べ物", r#"["eat"]"#, 0, 0),
        ];
        let out = rank(&rows, "eat", RESULT_LIMIT);
        assert_eq!(
            out.iter().map(|e| e.kanji.as_str()).collect::<Vec<_>>(),
            vec!["食べ物", "食べる", "偉い"]
        );
    }

    #[test]
    fn an_earlier_sense_beats_a_later_one() {
        let late = entry(1, "遅い", r#"["food","to eat"]"#, 0, 0);
        let early = entry(2, "早い", r#"["to eat","food"]"#, 0, 0);
        let out = rank(&[late, early], "eat", RESULT_LIMIT);
        assert_eq!(
            out.iter().map(|e| e.kanji.as_str()).collect::<Vec<_>>(),
            vec!["早い", "遅い"]
        );
    }

    #[test]
    fn a_noun_gloss_beats_a_later_verb_sense_for_plant() {
        let plant = entry(
            1,
            "植物",
            r#"[{"type":"structured-content","content":[{"tag":"span","content":"plant"},{"tag":"span","content":"vegetation"}]}]"#,
            0,
            0,
        );
        let stand = entry(
            2,
            "立てる",
            r#"["to stand","to set up","to erect","to plant"]"#,
            0,
            0,
        );
        let out = rank(&[stand, plant], "plant", RESULT_LIMIT);
        assert_eq!(
            out.iter().map(|e| e.kanji.as_str()).collect::<Vec<_>>(),
            vec!["植物", "立てる"]
        );
    }

    #[test]
    fn a_match_only_in_json_markup_is_discarded() {
        let row = entry(1, "日本語", r#"[{"tag":"span","content":"日本語"}]"#, 0, 0);
        assert!(rank(&[row], "span", RESULT_LIMIT).is_empty());
    }

    #[test]
    fn structured_jitendex_gloss_is_searchable_through_its_plain_text() {
        let row = entry(
            1,
            "食べる",
            r#"[{"type":"structured-content","content":[{"tag":"span","content":"to eat"}]}]"#,
            0,
            0,
        );
        assert_eq!(
            rank(&[row], "eat", RESULT_LIMIT)
                .iter()
                .map(|e| e.kanji.as_str())
                .collect::<Vec<_>>(),
            vec!["食べる"]
        );
    }

    #[test]
    fn duplicate_rows_collapse_to_the_best_match() {
        let weak = entry(1, "食べる", r#"["great"]"#, 0, 0);
        let strong = entry(1, "食べる", r#"["eat"]"#, 0, 0);
        let out = rank(&[weak, strong], "eat", RESULT_LIMIT);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].definitions, r#"["eat"]"#);
    }

    #[test]
    fn popularity_breaks_ties() {
        let low = entry(1, "語一", r#"["eat"]"#, 1, 0);
        let high = entry(2, "語二", r#"["eat"]"#, 10, 0);
        let out = rank(&[low, high], "eat", RESULT_LIMIT);
        assert_eq!(out[0].kanji, "語二");
    }

    #[test]
    fn results_are_capped_and_blank_queries_return_nothing() {
        let rows: Vec<DictionaryEntry> = (1..=10)
            .map(|id| entry(id, &format!("語{id}"), r#"["eat"]"#, 0, 0))
            .collect();
        assert_eq!(rank(&rows, "eat", 3).len(), 3);
        assert!(rank(&rows, "   ", RESULT_LIMIT).is_empty());
        assert_eq!(
            normalize_query("  To   Eat  "),
            Some("to eat".to_string())
        );
        assert_eq!(normalize_query(""), None);
    }

    #[test]
    fn the_fts_expression_is_tokenised_and_operator_safe() {
        assert_eq!(fts_query("plant"), Some("plant*".to_string()));
        assert_eq!(
            fts_query("to eat"),
            Some("to* AND eat*".to_string())
        );
        assert_eq!(
            fts_query("e-mail"),
            Some("e* AND mail*".to_string())
        );
        assert_eq!(fts_query("   "), None);
        assert_eq!(
            fts_query("plant OR food"),
            Some("plant* AND or* AND food*".to_string())
        );
    }

    #[test]
    fn query_is_capped_at_the_documented_literal_length() {
        let long = "a".repeat(QUERY_MAX + 20);
        assert_eq!(normalize_query(&long).unwrap().len(), QUERY_MAX);
    }

    #[test]
    fn the_candidate_cap_stays_inside_the_manual_lookup_budget_on_the_host() {
        let rows: Vec<DictionaryEntry> = (1..=CANDIDATE_LIMIT)
            .map(|id| entry(id as i64, &format!("語{id}"), &format!(r#"["to eat number {id}"]"#), 0, 0))
            .collect();
        let start = std::time::Instant::now();
        let out = rank(&rows, "eat", RESULT_LIMIT);
        let elapsed_ms = start.elapsed().as_millis();
        assert_eq!(out.len(), RESULT_LIMIT);
        assert!(
            elapsed_ms < 2_000,
            "ranking {} rows took {elapsed_ms}ms",
            rows.len()
        );
    }

    #[test]
    fn ranking_is_fast_when_many_rows_only_match_in_raw_json() {
        // ACCURATE_LIMIT prefilter path: >256 candidates where only a few
        // survive the literal prefilter.
        let mut rows: Vec<DictionaryEntry> = (1..=500)
            .map(|id| entry(id, &format!("語{id}"), r#"["nothing here"]"#, 0, 0))
            .collect();
        rows.push(entry(600, "当たり", r#"["to eat"]"#, 0, 0));
        let out = rank(&rows, "eat", RESULT_LIMIT);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].kanji, "当たり");
    }

    // —— database / index backfill ———————————————————————————————

    #[test]
    fn scan_answers_before_the_gloss_index_is_built() {
        let db = test_db("scan_fallback");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[entry(0, "食べる", r#"["to eat"]"#, 0, did)])
            .unwrap();
        assert!(gloss_index_pending(&db).unwrap());
        let out = search_definitions(&db, "eat", RESULT_LIMIT).unwrap();
        assert_eq!(
            out.iter().map(|e| e.kanji.as_str()).collect::<Vec<_>>(),
            vec!["食べる"]
        );
    }

    #[test]
    fn ensure_gloss_indexed_builds_rows_and_fts_and_marks_the_dictionary() {
        let db = test_db("ensure");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries(&[
            entry(0, "食べる", r#"["to eat"]"#, 0, did),
            entry(
                0,
                "植物",
                r#"[{"type":"structured-content","content":[{"tag":"span","content":"plant"}]}]"#,
                0,
                did,
            ),
        ])
        .unwrap();
        assert!(gloss_index_pending(&db).unwrap());
        assert!(db.find_by_definition_fts("eat*", 10).unwrap().is_empty());

        ensure_gloss_indexed(&db).unwrap();
        assert!(!gloss_index_pending(&db).unwrap());
        assert!(!db.find_by_definition_fts("eat*", 10).unwrap().is_empty());

        let metas = db.get_all_dictionaries().unwrap();
        assert!(metas[0].gloss_indexed);

        // Idempotent: a second call finds nothing pending and adds no rows.
        ensure_gloss_indexed(&db).unwrap();
        assert_eq!(search_definitions(&db, "plant", RESULT_LIMIT).unwrap().len(), 1);
        assert_eq!(search_definitions(&db, "eat", RESULT_LIMIT).unwrap().len(), 1);

        // Explicit rebuild still answers the same query.
        rebuild_gloss_index(&db).unwrap();
        assert_eq!(search_definitions(&db, "eat", RESULT_LIMIT).unwrap().len(), 1);
    }

    #[test]
    fn search_skips_disabled_dictionaries() {
        let db = test_db("disabled");
        let on = db.insert_dictionary("On", 0).unwrap();
        let off = db.insert_dictionary("Off", 1).unwrap();
        db.insert_entries_with_gloss(
            &[
                entry(0, "食べる", r#"["to eat"]"#, 0, on),
                entry(0, "食う", r#"["to eat"]"#, 0, off),
            ],
            true,
        )
        .unwrap();
        db.set_dictionary_gloss_indexed(on, true).unwrap();
        db.set_dictionary_gloss_indexed(off, true).unwrap();
        db.set_dictionary_enabled(off, false).unwrap();
        let out = search_definitions(&db, "eat", RESULT_LIMIT).unwrap();
        assert_eq!(
            out.iter().map(|e| e.dictionary_id).collect::<Vec<_>>(),
            vec![on]
        );
        db.set_dictionary_enabled(on, false).unwrap();
        assert!(search_definitions(&db, "eat", RESULT_LIMIT).unwrap().is_empty());
    }

    #[test]
    fn multiple_entries_rank_within_the_fts_candidate_set() {
        let db = test_db("fts_rank");
        let did = db.insert_dictionary("JMdict", 0).unwrap();
        db.insert_entries_with_gloss(
            &[
                entry(0, "立てる", r#"["to stand","to set up","to erect","to plant"]"#, 0, did),
                entry(0, "植物", r#"["plant","vegetation"]"#, 0, did),
            ],
            true,
        )
        .unwrap();
        db.set_dictionary_gloss_indexed(did, true).unwrap();
        let out = search_definitions(&db, "plant", RESULT_LIMIT).unwrap();
        assert_eq!(
            out.iter().map(|e| e.kanji.as_str()).collect::<Vec<_>>(),
            vec!["植物", "立てる"]
        );
    }

    #[test]
    fn blank_query_returns_empty() {
        let db = test_db("blank");
        assert!(search_definitions(&db, "   ", RESULT_LIMIT).unwrap().is_empty());
    }
}
