//! Bookmark storage, identity, ordering and CSV export (#67 / ADR 0001).
//!
//! Identity is the natural key `(kanji, reading, dictionary_name)`, never a
//! dictionary row/meta id: the importer replaces a dictionary by title and
//! reassigns every row id, while the dictionary name is the durable handle.
//! The plain definition text is snapshotted at save time so the bookmark
//! survives a deleted/renamed source dictionary. This module is the single
//! implementation shared by the desktop app and Android.

use anyhow::Result;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::data::db::DictionaryDatabase;
pub use crate::models::{BookmarkCandidate, BookmarkKey};

/// One saved headword row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bookmark {
    pub id: i64,
    pub kanji: String,
    pub reading: String,
    pub dictionary_name: String,
    /// Plain-text senses, snapshotted at save time.
    pub definitions_text: String,
    /// Unix epoch milliseconds.
    pub created_at: i64,
}

impl Bookmark {
    pub fn key(&self) -> BookmarkKey {
        BookmarkKey {
            kanji: self.kanji.clone(),
            reading: self.reading.clone(),
            dictionary_name: self.dictionary_name.clone(),
        }
    }
}

/// Current wall-clock time in Unix epoch milliseconds.
pub fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as i64)
        .unwrap_or(0)
}

/// All saved bookmarks (insertion order by row id; use [`sort_bookmarks`] for
/// the viewer's selected order).
pub fn list_bookmarks(db: &DictionaryDatabase) -> Result<Vec<Bookmark>> {
    db.get_all_bookmarks()
}

pub fn is_bookmarked(db: &DictionaryDatabase, key: &BookmarkKey) -> Result<bool> {
    db.is_bookmarked(key)
}

pub fn remove_bookmark(db: &DictionaryDatabase, key: &BookmarkKey) -> Result<bool> {
    db.delete_bookmark(key)
}

/// Toggle a bookmark and report the resulting state: `true` when the headword
/// is now bookmarked, `false` when it was removed. Uniqueness comes from the
/// table's unique index + `INSERT OR IGNORE`, so a double tap cannot create a
/// second row.
pub fn toggle_bookmark(db: &DictionaryDatabase, candidate: &BookmarkCandidate) -> Result<bool> {
    let key = candidate.key();
    if db.is_bookmarked(&key)? {
        db.delete_bookmark(&key)?;
        Ok(false)
    } else {
        let inserted = db.insert_bookmark(
            &candidate.kanji,
            &candidate.reading,
            &candidate.dictionary_name,
            &candidate.definitions_text,
            now_millis(),
        )?;
        // IGNORE yields false for a row that already exists (e.g. a stale
        // in-memory mirror); the headword IS bookmarked either way.
        Ok(inserted || db.is_bookmarked(&key)?)
    }
}

/// Viewer ordering. Default is insertion order (oldest first); `newest_first`
/// is the recency option. `created_at` ties break on row id so the order never
/// shuffles between reads.
pub fn sort_bookmarks(rows: &[Bookmark], newest_first: bool) -> Vec<Bookmark> {
    let mut out = rows.to_vec();
    if newest_first {
        out.sort_by(|a, b| {
            b.created_at
                .cmp(&a.created_at)
                .then_with(|| b.id.cmp(&a.id))
        });
    } else {
        out.sort_by(|a, b| {
            a.created_at
                .cmp(&b.created_at)
                .then_with(|| a.id.cmp(&b.id))
        });
    }
    out
}

/// Namespace mirroring mobile's `BookmarkSort`.
pub struct BookmarkSort;

impl BookmarkSort {
    pub fn apply(rows: &[Bookmark], newest_first: bool) -> Vec<Bookmark> {
        sort_bookmarks(rows, newest_first)
    }
}

pub const CSV_HEADER: &str = "kanji,reading,dictionary,definitions,added_at";

/// RFC 4180 field escaping: quote a field containing `,`, `"`, CR or LF and
/// double embedded quotes.
pub fn escape_csv_field(field: &str) -> String {
    let needs_quotes = field
        .chars()
        .any(|c| c == ',' || c == '"' || c == '\n' || c == '\r');
    if !needs_quotes {
        return field.to_string();
    }
    let mut out = String::with_capacity(field.len() + 2);
    out.push('"');
    for c in field.chars() {
        if c == '"' {
            out.push('"');
        }
        out.push(c);
    }
    out.push('"');
    out
}

/// Convert Unix epoch milliseconds to an ISO-8601 UTC timestamp
/// (`2026-09-16T12:34:56Z`), locale-independent.
pub fn timestamp_utc(epoch_millis: i64) -> String {
    let seconds = epoch_millis.div_euclid(1000);
    let days = seconds.div_euclid(86_400);
    let second_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = second_of_day / 3_600;
    let minute = (second_of_day % 3_600) / 60;
    let second = second_of_day % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn compact_utc(epoch_millis: i64) -> String {
    let seconds = epoch_millis.div_euclid(1000);
    let days = seconds.div_euclid(86_400);
    let second_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = second_of_day / 3_600;
    let minute = (second_of_day % 3_600) / 60;
    let second = second_of_day % 60;
    format!("{year:04}{month:02}{day:02}-{hour:02}{minute:02}{second:02}")
}

/// Howard Hinnant's civil-from-days algorithm (proleptic Gregorian, UTC).
fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32; // [1, 12]
    (if month <= 2 { year + 1 } else { year }, month, day)
}

/// `instant-jpdict-bookmarks-20260916-123456.csv` (UTC).
pub fn bookmark_csv_file_name(epoch_millis: i64) -> String {
    format!(
        "instant-jpdict-bookmarks-{}.csv",
        compact_utc(epoch_millis)
    )
}

/// Render bookmarks as RFC 4180 CSV with header
/// `kanji,reading,dictionary,definitions,added_at`.
pub fn bookmarks_csv(rows: &[Bookmark]) -> String {
    let mut out = String::new();
    out.push_str(CSV_HEADER);
    out.push('\n');
    for row in rows {
        out.push_str(&escape_csv_field(&row.kanji));
        out.push(',');
        out.push_str(&escape_csv_field(&row.reading));
        out.push(',');
        out.push_str(&escape_csv_field(&row.dictionary_name));
        out.push(',');
        out.push_str(&escape_csv_field(&row.definitions_text));
        out.push(',');
        out.push_str(&escape_csv_field(&timestamp_utc(row.created_at)));
        out.push('\n');
    }
    out
}

/// Load, sort and render all bookmarks from the database.
pub fn export_bookmarks_csv(db: &DictionaryDatabase, newest_first: bool) -> Result<String> {
    let rows = list_bookmarks(db)?;
    let sorted = sort_bookmarks(&rows, newest_first);
    Ok(bookmarks_csv(&sorted))
}

/// Namespace mirroring mobile's `BookmarkCsv`.
pub struct BookmarkCsv;

impl BookmarkCsv {
    pub const HEADER: &'static str = CSV_HEADER;

    pub fn escape(field: &str) -> String {
        escape_csv_field(field)
    }

    pub fn timestamp(epoch_millis: i64) -> String {
        timestamp_utc(epoch_millis)
    }

    pub fn file_name(epoch_millis: i64) -> String {
        bookmark_csv_file_name(epoch_millis)
    }

    pub fn render(rows: &[Bookmark]) -> String {
        bookmarks_csv(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bookmark(
        kanji: &str,
        reading: &str,
        dictionary: &str,
        definitions: &str,
        created_at: i64,
        id: i64,
    ) -> Bookmark {
        Bookmark {
            id,
            kanji: kanji.to_string(),
            reading: reading.to_string(),
            dictionary_name: dictionary.to_string(),
            definitions_text: definitions.to_string(),
            created_at,
        }
    }

    fn test_db(name: &str) -> DictionaryDatabase {
        let dir = std::env::temp_dir().join(format!(
            "ijd_bookmarks_{}_{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        DictionaryDatabase::open(dir.join("d.db")).unwrap()
    }

    // —— identity ————————————————————————————————————————————————

    #[test]
    fn same_headword_and_dictionary_is_the_same_key() {
        let a = BookmarkCandidate {
            kanji: "食べる".into(),
            reading: "たべる".into(),
            dictionary_name: "JMdict".into(),
            definitions_text: String::new(),
        };
        let b = BookmarkCandidate {
            kanji: "食べる".into(),
            reading: "たべる".into(),
            dictionary_name: "JMdict".into(),
            definitions_text: "different snapshot".into(),
        };
        assert_eq!(a.key(), b.key());
    }

    #[test]
    fn same_headword_in_two_dictionaries_is_not_the_same_key() {
        let jm = BookmarkCandidate {
            kanji: "食べる".into(),
            reading: "たべる".into(),
            dictionary_name: "JMdict".into(),
            definitions_text: String::new(),
        };
        let kd = BookmarkCandidate {
            kanji: "食べる".into(),
            reading: "たべる".into(),
            dictionary_name: "KANJIDIC".into(),
            definitions_text: String::new(),
        };
        assert_ne!(jm.key(), kd.key());
    }

    #[test]
    fn key_depends_only_on_glyph_reading_and_dictionary() {
        let before = BookmarkCandidate {
            kanji: "君".into(),
            reading: "きみ".into(),
            dictionary_name: "JMdict".into(),
            definitions_text: "old".into(),
        };
        let after = BookmarkCandidate {
            kanji: "君".into(),
            reading: "きみ".into(),
            dictionary_name: "JMdict".into(),
            definitions_text: "new, corrected".into(),
        };
        assert_eq!(before.key(), after.key());
        assert_eq!(
            after.key(),
            BookmarkKey {
                kanji: "君".into(),
                reading: "きみ".into(),
                dictionary_name: "JMdict".into(),
            }
        );
    }

    // —— ordering ———————————————————————————————————————————————

    #[test]
    fn default_order_is_oldest_first() {
        let rows = vec![
            bookmark("b", "b", "d", "a sense", 20, 2),
            bookmark("a", "a", "d", "a sense", 10, 1),
            bookmark("c", "c", "d", "a sense", 30, 3),
        ];
        assert_eq!(
            BookmarkSort::apply(&rows, false)
                .into_iter()
                .map(|b| b.kanji)
                .collect::<Vec<_>>(),
            vec!["a", "b", "c"]
        );
    }

    #[test]
    fn recency_option_is_newest_first() {
        let rows = vec![
            bookmark("b", "b", "d", "a sense", 20, 2),
            bookmark("a", "a", "d", "a sense", 10, 1),
            bookmark("c", "c", "d", "a sense", 30, 3),
        ];
        assert_eq!(
            BookmarkSort::apply(&rows, true)
                .into_iter()
                .map(|b| b.kanji)
                .collect::<Vec<_>>(),
            vec!["c", "b", "a"]
        );
    }

    #[test]
    fn timestamp_ties_break_on_id_deterministically() {
        let rows = vec![
            bookmark("first", "x", "d", "a sense", 5, 1),
            bookmark("second", "x", "d", "a sense", 5, 2),
        ];
        assert_eq!(
            BookmarkSort::apply(&rows, false)
                .into_iter()
                .map(|b| b.kanji)
                .collect::<Vec<_>>(),
            vec!["first", "second"]
        );
        assert_eq!(
            BookmarkSort::apply(&rows, true)
                .into_iter()
                .map(|b| b.kanji)
                .collect::<Vec<_>>(),
            vec!["second", "first"]
        );
    }

    // —— CSV escaping ———————————————————————————————————————————

    #[test]
    fn plain_fields_are_not_quoted() {
        assert_eq!(BookmarkCsv::escape("hello"), "hello");
        assert_eq!(BookmarkCsv::escape("食べる"), "食べる");
    }

    #[test]
    fn commas_force_quotes_and_are_preserved() {
        assert_eq!(BookmarkCsv::escape("a, b"), "\"a, b\"");
    }

    #[test]
    fn quotes_are_doubled_inside_a_quoted_field() {
        assert_eq!(BookmarkCsv::escape("say \"hi\""), "\"say \"\"hi\"\"\"");
    }

    #[test]
    fn newlines_force_quotes_and_are_preserved() {
        assert_eq!(BookmarkCsv::escape("line1\nline2"), "\"line1\nline2\"");
        assert_eq!(
            BookmarkCsv::escape("line1\r\nline2"),
            "\"line1\r\nline2\""
        );
    }

    #[test]
    fn render_writes_a_header_and_one_row_per_bookmark() {
        let csv = BookmarkCsv::render(&[bookmark(
            "食",
            "しょく",
            "JMdict",
            "eat, food",
            0,
            1,
        )]);
        let lines: Vec<&str> = csv.trim_end_matches('\n').split('\n').collect();
        assert_eq!(lines[0], "kanji,reading,dictionary,definitions,added_at");
        assert_eq!(lines[1], "食,しょく,JMdict,\"eat, food\",1970-01-01T00:00:00Z");
    }

    #[test]
    fn render_keeps_a_multiline_definition_inside_one_quoted_field() {
        let csv = BookmarkCsv::render(&[bookmark(
            "食",
            "しょく",
            "JMdict",
            "line one\nline, two \"quoted\"",
            0,
            1,
        )]);
        assert_eq!(
            csv,
            "kanji,reading,dictionary,definitions,added_at\n\
             食,しょく,JMdict,\"line one\nline, two \"\"quoted\"\"\",1970-01-01T00:00:00Z\n"
        );
    }

    #[test]
    fn file_name_and_timestamp_are_utc_and_locale_independent() {
        assert_eq!(
            BookmarkCsv::file_name(1_789_562_096_000),
            "instant-jpdict-bookmarks-20260916-123456.csv"
        );
        assert_eq!(
            BookmarkCsv::timestamp(1_789_562_096_000),
            "2026-09-16T12:34:56Z"
        );
        assert_eq!(
            BookmarkCsv::timestamp(0),
            "1970-01-01T00:00:00Z"
        );
    }

    // —— database CRUD / toggle —————————————————————————————————

    #[test]
    fn toggle_inserts_then_deletes_and_never_duplicates() {
        let db = test_db("toggle");
        let candidate = BookmarkCandidate {
            kanji: "食べる".into(),
            reading: "たべる".into(),
            dictionary_name: "JMdict".into(),
            definitions_text: "to eat".into(),
        };
        assert!(!is_bookmarked(&db, &candidate.key()).unwrap());
        assert!(toggle_bookmark(&db, &candidate).unwrap());
        assert!(is_bookmarked(&db, &candidate.key()).unwrap());

        // Second insert with the same natural key is ignored (even when the
        // toggle's first branch is bypassed).
        assert!(!db
            .insert_bookmark("食べる", "たべる", "JMdict", "other", 99)
            .unwrap());

        let rows = list_bookmarks(&db).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].definitions_text, "to eat");

        assert!(!toggle_bookmark(&db, &candidate).unwrap());
        assert!(!is_bookmarked(&db, &candidate.key()).unwrap());
        assert!(list_bookmarks(&db).unwrap().is_empty());
    }

    #[test]
    fn bookmarks_survive_dictionary_delete_and_reimport() {
        let db = test_db("survive");
        let did = db.insert_dictionary("JMdict [2026-09-15]", 0).unwrap();
        let candidate = BookmarkCandidate {
            kanji: "君".into(),
            reading: "きみ".into(),
            dictionary_name: "JMdict [2026-09-15]".into(),
            definitions_text: "you".into(),
        };
        assert!(toggle_bookmark(&db, &candidate).unwrap());
        db.delete_dictionary(did).unwrap();
        // Recreate a fresh dictionary with the same name; bookmark identity
        // does not depend on row ids.
        db.insert_dictionary("JMdict [2026-09-15]", 0).unwrap();
        assert!(is_bookmarked(&db, &candidate.key()).unwrap());
        let csv = export_bookmarks_csv(&db, false).unwrap();
        assert!(csv.contains("君,きみ,JMdict [2026-09-15],you,"));
    }

    #[test]
    fn toggle_returns_true_when_an_ignored_row_already_exists() {
        let db = test_db("ignored");
        let candidate = BookmarkCandidate {
            kanji: "猫".into(),
            reading: "ねこ".into(),
            dictionary_name: "JMdict".into(),
            definitions_text: "cat".into(),
        };
        assert!(db
            .insert_bookmark("猫", "ねこ", "JMdict", "cat", 1)
            .unwrap());
        // Toggle sees it bookmarked and removes it; then insert again.
        assert!(!toggle_bookmark(&db, &candidate).unwrap());
        assert!(toggle_bookmark(&db, &candidate).unwrap());
        assert!(list_bookmarks(&db).unwrap().len() == 1);
    }
}
