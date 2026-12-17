//! SQLite database connection and schema management.
//!
//! This is the single shared dictionary schema for the desktop app and the
//! Android host. The database is a fresh schema (no in-place migrations): the
//! schema version lives in `PRAGMA user_version`, and a database whose version
//! differs is dropped and recreated. Reinstalling dictionaries is trivial, so
//! keeping old Room/PC schemas around would buy nothing and would leave the
//! two clients on different columns forever.

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension};
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::data::models::{DictionaryEntry, DictionaryMeta, DictionaryTag};
use crate::models::BookmarkKey;

// Compatibility path for the bundled-dictionary module; the implementation
// and its single source of truth live in `data::catalog`.
pub(crate) use crate::data::catalog::name_matches_family;

/// Current schema version stored in `PRAGMA user_version`. Bump whenever the
/// fresh schema changes; opening an older/newer database recreates it.
pub const SCHEMA_VERSION: i64 = 1;

/// The full fresh schema. Kept in one SQL batch so table creation, indexes,
/// the gloss FTS table/triggers and the bookmark unique index can never drift
/// apart between platforms.
const SCHEMA_SQL: &str = "
CREATE TABLE dictionary_meta (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1,
    built_in INTEGER NOT NULL DEFAULT 0,
    catalog_id TEXT,
    gloss_indexed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE dictionary (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kanji TEXT NOT NULL,
    reading TEXT NOT NULL,
    definitions TEXT NOT NULL DEFAULT '',
    rules TEXT NOT NULL DEFAULT '',
    popularity INTEGER NOT NULL DEFAULT 0,
    dictionary_id INTEGER NOT NULL,
    onyomi TEXT,
    kunyomi TEXT,
    jlpt TEXT,
    FOREIGN KEY (dictionary_id) REFERENCES dictionary_meta(id)
);

CREATE INDEX idx_dictionary_kanji ON dictionary(kanji);
CREATE INDEX idx_dictionary_reading ON dictionary(reading);
CREATE INDEX idx_dictionary_dict_id ON dictionary(dictionary_id);

CREATE TABLE dictionary_tag (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT '',
    order_val INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    popularity INTEGER NOT NULL DEFAULT 0,
    dictionary_id INTEGER NOT NULL,
    FOREIGN KEY (dictionary_id) REFERENCES dictionary_meta(id)
);

CREATE INDEX idx_tag_name ON dictionary_tag(name);
CREATE INDEX idx_tag_dict_id ON dictionary_tag(dictionary_id);

CREATE TABLE dictionary_gloss (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id INTEGER NOT NULL,
    dictionary_id INTEGER NOT NULL,
    text TEXT NOT NULL
);

CREATE INDEX idx_gloss_entry_id ON dictionary_gloss(entry_id);
CREATE INDEX idx_gloss_dictionary_id ON dictionary_gloss(dictionary_id);

CREATE VIRTUAL TABLE dictionary_gloss_fts USING fts5(
    text,
    content='dictionary_gloss',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER dictionary_gloss_ai AFTER INSERT ON dictionary_gloss BEGIN
    INSERT INTO dictionary_gloss_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER dictionary_gloss_ad AFTER DELETE ON dictionary_gloss BEGIN
    INSERT INTO dictionary_gloss_fts(dictionary_gloss_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER dictionary_gloss_au AFTER UPDATE ON dictionary_gloss BEGIN
    INSERT INTO dictionary_gloss_fts(dictionary_gloss_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
    INSERT INTO dictionary_gloss_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TABLE bookmark (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kanji TEXT NOT NULL,
    reading TEXT NOT NULL,
    dictionary_name TEXT NOT NULL,
    definitions_text TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE UNIQUE INDEX idx_bookmark_key ON bookmark(kanji, reading, dictionary_name);
";

/// Thread-safe SQLite database handle.
pub struct DictionaryDatabase {
    conn: Arc<Mutex<Connection>>,
}

fn entry_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<DictionaryEntry> {
    Ok(DictionaryEntry {
        id: row.get(0)?,
        kanji: row.get(1)?,
        reading: row.get(2)?,
        definitions: row.get(3)?,
        rules: row.get(4)?,
        popularity: row.get(5)?,
        dictionary_id: row.get(6)?,
        onyomi: row.get(7)?,
        kunyomi: row.get(8)?,
        jlpt: row.get(9)?,
    })
}

fn meta_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<DictionaryMeta> {
    Ok(DictionaryMeta {
        id: row.get(0)?,
        name: row.get(1)?,
        priority: row.get(2)?,
        enabled: row.get::<_, i32>(3)? != 0,
        built_in: row.get::<_, i32>(4)? != 0,
        catalog_id: row.get(5)?,
        gloss_indexed: row.get::<_, i32>(6)? != 0,
    })
}

impl DictionaryDatabase {
    /// Open or create a dictionary database at the given path.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let conn = Connection::open(path).context("Failed to open dictionary database")?;
        let db = Self {
            conn: Arc::new(Mutex::new(conn)),
        };
        db.init_schema()?;
        Ok(db)
    }

    /// Open a fresh in-memory database (tests / ephemeral consumers).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("Failed to open in-memory database")?;
        let db = Self {
            conn: Arc::new(Mutex::new(conn)),
        };
        db.init_schema()?;
        Ok(db)
    }

    fn init_schema(&self) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        let version: i64 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        if version == SCHEMA_VERSION {
            return Ok(());
        }

        // No backwards compatibility: any other version (including a pre-versioned
        // Room/PC database at 0) is dropped and recreated from scratch.
        conn.execute_batch(
            "
            DROP TRIGGER IF EXISTS dictionary_gloss_ai;
            DROP TRIGGER IF EXISTS dictionary_gloss_ad;
            DROP TRIGGER IF EXISTS dictionary_gloss_au;
            DROP TABLE IF EXISTS dictionary_gloss_fts;
            DROP TABLE IF EXISTS dictionary_gloss;
            DROP TABLE IF EXISTS bookmark;
            DROP TABLE IF EXISTS dictionary_tag;
            DROP TABLE IF EXISTS dictionary;
            DROP TABLE IF EXISTS dictionary_meta;
            ",
        )?;
        conn.execute_batch(SCHEMA_SQL)?;
        conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        Ok(())
    }

    fn delete_dictionary_locked(conn: &mut Connection, dictionary_id: i64) -> Result<()> {
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM dictionary_gloss WHERE dictionary_id = ?1",
            [dictionary_id],
        )?;
        tx.execute(
            "DELETE FROM dictionary WHERE dictionary_id = ?1",
            [dictionary_id],
        )?;
        tx.execute(
            "DELETE FROM dictionary_tag WHERE dictionary_id = ?1",
            [dictionary_id],
        )?;
        tx.execute("DELETE FROM dictionary_meta WHERE id = ?1", [dictionary_id])?;
        tx.commit()?;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Dictionary meta CRUD
    // -------------------------------------------------------------------------

    /// Insert a plain dictionary row at `priority` (test/helper convenience).
    pub fn insert_dictionary(&self, name: &str, priority: i32) -> Result<i64> {
        self.insert_dictionary_with(name, priority, false, None)
    }

    /// Insert a meta row with the full provenance the importer tracks.
    /// `built_in` starts false for a bundled import and is flipped by
    /// [`Self::set_dictionary_built_in`] only after every bank has landed.
    pub fn insert_dictionary_with(
        &self,
        name: &str,
        priority: i32,
        built_in: bool,
        catalog_id: Option<&str>,
    ) -> Result<i64> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO dictionary_meta (name, priority, built_in, catalog_id)
             VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![name, priority, built_in, catalog_id],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub fn get_all_dictionaries(&self) -> Result<Vec<DictionaryMeta>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, name, priority, enabled, built_in, catalog_id, gloss_indexed
             FROM dictionary_meta ORDER BY priority ASC, id ASC",
        )?;
        let dicts = stmt
            .query_map([], meta_from_row)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(dicts)
    }

    /// Alias used by the shared binding vocabulary.
    pub fn all_dictionaries(&self) -> Result<Vec<DictionaryMeta>> {
        self.get_all_dictionaries()
    }

    pub fn find_dictionary_by_name(&self, name: &str) -> Result<Option<DictionaryMeta>> {
        let conn = self.conn.lock().unwrap();
        Ok(conn
            .query_row(
                "SELECT id, name, priority, enabled, built_in, catalog_id, gloss_indexed
                 FROM dictionary_meta WHERE name = ?1 LIMIT 1",
                [name],
                meta_from_row,
            )
            .optional()?)
    }

    pub fn delete_dictionary(&self, dictionary_id: i64) -> Result<()> {
        let mut conn = self.conn.lock().unwrap();
        Self::delete_dictionary_locked(&mut conn, dictionary_id)
    }

    /// Remove any existing dictionary with this declared title, so a re-import
    /// replaces it instead of stacking a duplicate.
    pub fn delete_dictionary_by_name(&self, name: &str) -> Result<()> {
        let mut conn = self.conn.lock().unwrap();
        let ids: Vec<i64> = {
            let mut stmt = conn.prepare("SELECT id FROM dictionary_meta WHERE name = ?1")?;
            let rows = stmt.query_map([name], |row| row.get(0))?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        for id in ids {
            Self::delete_dictionary_locked(&mut conn, id)?;
        }
        Ok(())
    }

    pub fn update_dictionary_name(&self, dictionary_id: i64, name: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE dictionary_meta SET name = ?1 WHERE id = ?2",
            rusqlite::params![name, dictionary_id],
        )?;
        Ok(())
    }

    pub fn update_dictionary_priority(&self, dictionary_id: i64, priority: i32) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE dictionary_meta SET priority = ?1 WHERE id = ?2",
            rusqlite::params![priority, dictionary_id],
        )?;
        Ok(())
    }

    pub fn set_dictionary_enabled(&self, dictionary_id: i64, enabled: bool) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE dictionary_meta SET enabled = ?1 WHERE id = ?2",
            rusqlite::params![enabled, dictionary_id],
        )?;
        Ok(())
    }

    /// Flip the completion marker on a bundled import. It is set only once
    /// every bank is written, so a half-finished install stays non-built-in
    /// and is retried next start.
    pub fn set_dictionary_built_in(&self, dictionary_id: i64, built_in: bool) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE dictionary_meta SET built_in = ?1 WHERE id = ?2",
            rusqlite::params![built_in, dictionary_id],
        )?;
        Ok(())
    }

    /// Record whether the English gloss index has been built for a dictionary.
    pub fn set_dictionary_gloss_indexed(&self, dictionary_id: i64, indexed: bool) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE dictionary_meta SET gloss_indexed = ?1 WHERE id = ?2",
            rusqlite::params![indexed, dictionary_id],
        )?;
        Ok(())
    }

    pub fn has_built_in(&self) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        let found: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM dictionary_meta WHERE built_in = 1 LIMIT 1",
                [],
                |row| row.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    pub fn get_max_priority(&self) -> Result<Option<i32>> {
        let conn = self.conn.lock().unwrap();
        let val: Option<i64> = conn.query_row(
            "SELECT MAX(priority) FROM dictionary_meta",
            [],
            |row| row.get(0),
        )?;
        Ok(val.map(|v| v as i32))
    }

    /// id → display name for every dictionary, used for per-entry source
    /// captions.
    pub fn dictionary_names(&self) -> Result<std::collections::HashMap<i64, String>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT id, name FROM dictionary_meta")?;
        let names = stmt
            .query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)))?
            .collect::<Result<std::collections::HashMap<_, _>, _>>()?;
        Ok(names)
    }

    // -------------------------------------------------------------------------
    // Entry CRUD
    // -------------------------------------------------------------------------

    pub fn insert_entries(&self, entries: &[DictionaryEntry]) -> Result<()> {
        self.insert_entries_impl(entries, false)
    }

    /// Insert entries and, when `index_gloss` is true, write one
    /// `dictionary_gloss` row per entry with its plain-text definitions. The
    /// FTS triggers keep `dictionary_gloss_fts` in step.
    pub fn insert_entries_with_gloss(
        &self,
        entries: &[DictionaryEntry],
        index_gloss: bool,
    ) -> Result<()> {
        self.insert_entries_impl(entries, index_gloss)
    }

    fn insert_entries_impl(&self, entries: &[DictionaryEntry], index_gloss: bool) -> Result<()> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        for entry in entries {
            tx.execute(
                "INSERT OR REPLACE INTO dictionary
                 (kanji, reading, definitions, rules, popularity, dictionary_id, onyomi, kunyomi, jlpt)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                rusqlite::params![
                    &entry.kanji,
                    &entry.reading,
                    &entry.definitions,
                    &entry.rules,
                    entry.popularity,
                    entry.dictionary_id,
                    &entry.onyomi,
                    &entry.kunyomi,
                    &entry.jlpt,
                ],
            )?;
            if index_gloss {
                let entry_id = tx.last_insert_rowid();
                let text = crate::definition_format::plain_text(&entry.definitions);
                tx.execute(
                    "INSERT INTO dictionary_gloss (entry_id, dictionary_id, text)
                     VALUES (?1, ?2, ?3)",
                    rusqlite::params![entry_id, entry.dictionary_id, text],
                )?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Find entries matching any of the given texts (against kanji or reading).
    /// Only enabled dictionaries are searched. Results are ordered by
    /// dictionary priority ascending, then entry popularity descending.
    pub fn find_by_texts(&self, texts: &[String]) -> Result<Vec<DictionaryEntry>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let placeholders = texts.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT d.id, d.kanji, d.reading, d.definitions, d.rules, d.popularity,
                    d.dictionary_id, d.onyomi, d.kunyomi, d.jlpt
             FROM dictionary d
             JOIN dictionary_meta m ON d.dictionary_id = m.id
             WHERE m.enabled = 1
               AND (d.kanji IN ({}) OR d.reading IN ({}))
             ORDER BY m.priority ASC, d.popularity DESC",
            placeholders, placeholders
        );

        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(&sql)?;

        // Bind texts twice — once for kanji IN, once for reading IN.
        let params: Vec<&dyn rusqlite::ToSql> = texts
            .iter()
            .map(|t| t as &dyn rusqlite::ToSql)
            .chain(texts.iter().map(|t| t as &dyn rusqlite::ToSql))
            .collect();

        let entries = stmt
            .query_map(rusqlite::params_from_iter(params.iter()), entry_from_row)?
            .collect::<Result<Vec<_>, _>>()?;

        Ok(entries)
    }

    pub fn get_entry_count(&self) -> Result<i64> {
        let conn = self.conn.lock().unwrap();
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM dictionary", [], |row| row.get(0))?;
        Ok(count)
    }

    // -------------------------------------------------------------------------
    // Tag CRUD
    // -------------------------------------------------------------------------

    pub fn insert_tags(&self, tags: &[DictionaryTag]) -> Result<()> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        for tag in tags {
            tx.execute(
                "INSERT OR REPLACE INTO dictionary_tag
                 (name, category, order_val, notes, popularity, dictionary_id)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                rusqlite::params![
                    &tag.name,
                    &tag.category,
                    tag.order,
                    &tag.notes,
                    tag.popularity,
                    tag.dictionary_id,
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn get_tags_for_dictionary(&self, dictionary_id: i64) -> Result<Vec<DictionaryTag>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, name, category, order_val, notes, popularity, dictionary_id
             FROM dictionary_tag WHERE dictionary_id = ?1 ORDER BY id ASC",
        )?;
        let tags = stmt
            .query_map([dictionary_id], |row| {
                Ok(DictionaryTag {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    category: row.get(2)?,
                    order: row.get(3)?,
                    notes: row.get(4)?,
                    popularity: row.get(5)?,
                    dictionary_id: row.get(6)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(tags)
    }

    // -------------------------------------------------------------------------
    // Gloss index CRUD + queries
    // -------------------------------------------------------------------------

    /// Insert raw gloss rows `(entry_id, dictionary_id, text)`. FTS triggers
    /// keep the external-content index current.
    pub fn insert_glosses(&self, rows: &[(i64, i64, String)]) -> Result<()> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        for (entry_id, dictionary_id, text) in rows {
            tx.execute(
                "INSERT INTO dictionary_gloss (entry_id, dictionary_id, text)
                 VALUES (?1, ?2, ?3)",
                rusqlite::params![entry_id, dictionary_id, text],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn delete_glosses_for_dictionary(&self, dictionary_id: i64) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "DELETE FROM dictionary_gloss WHERE dictionary_id = ?1",
            [dictionary_id],
        )?;
        Ok(())
    }

    /// Rows needed to (re)build the gloss table, keyed by entry id. Returns
    /// `(entry_id, definitions)` in id order so batching by offset is stable.
    pub fn gloss_source_rows(
        &self,
        dictionary_id: i64,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<(i64, String)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, definitions FROM dictionary
             WHERE dictionary_id = ?1
             ORDER BY id
             LIMIT ?2 OFFSET ?3",
        )?;
        let rows = stmt
            .query_map(
                rusqlite::params![dictionary_id, limit, offset],
                |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Dictionaries whose gloss table has not been built yet. Built-in
    /// dictionaries (the bundled pitch zip) are intentionally never indexed.
    pub fn dictionaries_pending_gloss_index(&self) -> Result<Vec<DictionaryMeta>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, name, priority, enabled, built_in, catalog_id, gloss_indexed
             FROM dictionary_meta
             WHERE gloss_indexed = 0 AND built_in = 0
             ORDER BY priority ASC, id ASC",
        )?;
        let rows = stmt
            .query_map([], meta_from_row)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn gloss_index_pending(&self) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        let found: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM dictionary_meta
                 WHERE gloss_indexed = 0 AND built_in = 0 LIMIT 1",
                [],
                |row| row.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    /// Rebuild the FTS index from the content table. Triggers normally keep it
    /// in sync; this is the recovery/backfill path after bulk rewrites.
    pub fn rebuild_gloss_index(&self) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO dictionary_gloss_fts(dictionary_gloss_fts) VALUES('rebuild')",
            [],
        )?;
        Ok(())
    }

    /// Bounded literal-substring scan over stored definitions (fast pass;
    /// mirrors Android's `findByDefinition`).
    pub fn find_by_definition_scan(&self, query: &str, limit: usize) -> Result<Vec<DictionaryEntry>> {
        let needle = query.to_lowercase();
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT d.id, d.kanji, d.reading, d.definitions, d.rules, d.popularity,
                    d.dictionary_id, d.onyomi, d.kunyomi, d.jlpt
             FROM dictionary d
             JOIN dictionary_meta m ON d.dictionary_id = m.id
             WHERE m.enabled = 1
               AND instr(lower(d.definitions), ?1) > 0
             ORDER BY
               CASE WHEN instr(lower(d.definitions), '\"' || ?1 || '\"') > 0 THEN 0 ELSE 1 END,
               instr(lower(d.definitions), ?1) ASC,
               m.priority ASC,
               d.popularity DESC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(
                rusqlite::params![needle, limit as i64],
                entry_from_row,
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Slower fallback scan that strips the exact `"query":` JSON key spelling
    /// first, so a word like `content` does not match every structured row's
    /// JSON keys.
    pub fn find_by_definition_excluding_keys(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<DictionaryEntry>> {
        let needle = query.to_lowercase();
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT d.id, d.kanji, d.reading, d.definitions, d.rules, d.popularity,
                    d.dictionary_id, d.onyomi, d.kunyomi, d.jlpt
             FROM dictionary d
             JOIN dictionary_meta m ON d.dictionary_id = m.id
             WHERE m.enabled = 1
               AND instr(
                   lower(replace(d.definitions, '\"' || ?1 || '\":', '')),
                   ?1
               ) > 0
             ORDER BY
               CASE WHEN instr(lower(d.definitions), '\"' || ?1 || '\"') > 0 THEN 0 ELSE 1 END,
               instr(lower(d.definitions), ?1) ASC,
               m.priority ASC,
               d.popularity DESC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(
                rusqlite::params![needle, limit as i64],
                entry_from_row,
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Indexed English-gloss lookup: FTS rowids map back to dictionary rows.
    pub fn find_by_definition_fts(
        &self,
        fts_query: &str,
        limit: usize,
    ) -> Result<Vec<DictionaryEntry>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT DISTINCT d.id, d.kanji, d.reading, d.definitions, d.rules, d.popularity,
                    d.dictionary_id, d.onyomi, d.kunyomi, d.jlpt
             FROM dictionary d
             JOIN dictionary_meta m ON d.dictionary_id = m.id
             JOIN dictionary_gloss g ON g.entry_id = d.id
             JOIN dictionary_gloss_fts f ON f.rowid = g.id
             WHERE f.text MATCH ?1
               AND m.enabled = 1
             ORDER BY m.priority ASC, d.popularity DESC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(
                rusqlite::params![fts_query, limit as i64],
                entry_from_row,
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    // -------------------------------------------------------------------------
    // Bookmark CRUD
    // -------------------------------------------------------------------------

    /// Insert with IGNORE semantics: returns true when a row was inserted,
    /// false when the natural key already existed.
    pub fn insert_bookmark(
        &self,
        kanji: &str,
        reading: &str,
        dictionary_name: &str,
        definitions_text: &str,
        created_at: i64,
    ) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute(
            "INSERT OR IGNORE INTO bookmark
             (kanji, reading, dictionary_name, definitions_text, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![kanji, reading, dictionary_name, definitions_text, created_at],
        )?;
        Ok(changed > 0)
    }

    /// Delete by natural key; returns true when a row was removed.
    pub fn delete_bookmark(&self, key: &BookmarkKey) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute(
            "DELETE FROM bookmark
             WHERE kanji = ?1 AND reading = ?2 AND dictionary_name = ?3",
            rusqlite::params![key.kanji, key.reading, key.dictionary_name],
        )?;
        Ok(changed > 0)
    }

    pub fn is_bookmarked(&self, key: &BookmarkKey) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        let found: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM bookmark
                 WHERE kanji = ?1 AND reading = ?2 AND dictionary_name = ?3 LIMIT 1",
                rusqlite::params![key.kanji, key.reading, key.dictionary_name],
                |row| row.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    pub fn get_all_bookmarks(&self) -> Result<Vec<crate::data::bookmarks::Bookmark>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, kanji, reading, dictionary_name, definitions_text, created_at
             FROM bookmark ORDER BY id ASC",
        )?;
        let rows = stmt
            .query_map([], |row| {
                Ok(crate::data::bookmarks::Bookmark {
                    id: row.get(0)?,
                    kanji: row.get(1)?,
                    reading: row.get(2)?,
                    dictionary_name: row.get(3)?,
                    definitions_text: row.get(4)?,
                    created_at: row.get(5)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db(name: &str) -> DictionaryDatabase {
        let dir = std::env::temp_dir().join(format!("ijd_db_{}_{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        DictionaryDatabase::open(dir.join("d.db")).unwrap()
    }

    #[test]
    fn lookup_skips_disabled_dictionaries() {
        let db = temp_db("enabled");
        let on = db.insert_dictionary("On", 0).unwrap();
        let off = db.insert_dictionary("Off", 1).unwrap();
        db.insert_entries(&[
            DictionaryEntry::new(
                "分".into(), "ぶん".into(), r#"["on"]"#.into(), String::new(), 0, on,
            ),
            DictionaryEntry::new(
                "分".into(), "ぶん".into(), r#"["off"]"#.into(), String::new(), 0, off,
            ),
        ])
        .unwrap();
        assert_eq!(db.find_by_texts(&["分".to_string()]).unwrap().len(), 2);
        db.set_dictionary_enabled(off, false).unwrap();
        let rows = db.find_by_texts(&["分".to_string()]).unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].definitions.contains("on"));
        db.set_dictionary_enabled(off, true).unwrap();
        assert_eq!(db.find_by_texts(&["分".to_string()]).unwrap().len(), 2);
    }

    #[test]
    fn dictionary_names_maps_ids_to_titles() {
        let db = temp_db("names");
        let id = db.insert_dictionary("Jitendex.org", 0).unwrap();
        let names = db.dictionary_names().unwrap();
        assert_eq!(names.get(&id).map(String::as_str), Some("Jitendex.org"));
    }

    #[test]
    fn dictionaries_are_ordered_by_priority_and_metadata_updates_round_trip() {
        let db = temp_db("order");
        let first = db.insert_dictionary("First", 5).unwrap();
        let second = db.insert_dictionary("Second", 1).unwrap();
        assert_eq!(
            db.get_all_dictionaries()
                .unwrap()
                .into_iter()
                .map(|d| d.name)
                .collect::<Vec<_>>(),
            vec!["Second", "First"]
        );
        db.update_dictionary_priority(first, 0).unwrap();
        db.update_dictionary_name(first, "Renamed").unwrap();
        let all = db.all_dictionaries().unwrap();
        assert_eq!(all[0].name, "Renamed");
        assert_eq!(all[1].id, second);

        let built = db
            .insert_dictionary_with("Bundled", 9, true, Some("pitch"))
            .unwrap();
        assert!(db.has_built_in().unwrap());
        db.set_dictionary_built_in(built, false).unwrap();
        assert!(!db.has_built_in().unwrap());
    }

    #[test]
    fn deleting_a_dictionary_removes_entries_tags_and_glosses() {
        let db = temp_db("delete");
        let did = db.insert_dictionary("Ask", 0).unwrap();
        db.insert_entries_with_gloss(
            &[DictionaryEntry::new(
                "食".into(),
                "しょく".into(),
                r#"["eat"]"#.into(),
                String::new(),
                0,
                did,
            )],
            true,
        )
        .unwrap();
        db.insert_tags(&[DictionaryTag {
            id: 0,
            name: "v1".into(),
            category: "pos".into(),
            order: 1,
            notes: String::new(),
            popularity: 0,
            dictionary_id: did,
        }])
        .unwrap();
        assert_eq!(db.get_entry_count().unwrap(), 1);
        assert_eq!(db.get_tags_for_dictionary(did).unwrap().len(), 1);

        db.delete_dictionary(did).unwrap();
        assert_eq!(db.get_entry_count().unwrap(), 0);
        assert!(db.get_all_dictionaries().unwrap().is_empty());
        assert!(db.get_tags_for_dictionary(did).unwrap().is_empty());
        // The FTS index no longer finds the deleted dictionary's gloss.
        assert!(db.find_by_definition_fts("eat*", 10).unwrap().is_empty());
    }

    #[test]
    fn delete_dictionary_by_name_replaces_and_cleans_everything() {
        let db = temp_db("delete_name");
        let did = db.insert_dictionary("Ask", 0).unwrap();
        db.insert_entries_with_gloss(
            &[DictionaryEntry::new(
                "食".into(),
                "しょく".into(),
                r#"["eat"]"#.into(),
                String::new(),
                0,
                did,
            )],
            true,
        )
        .unwrap();
        db.delete_dictionary_by_name("Ask").unwrap();
        assert_eq!(db.get_entry_count().unwrap(), 0);
        assert!(db.get_all_dictionaries().unwrap().is_empty());
        assert!(db.find_by_definition_fts("eat*", 10).unwrap().is_empty());
    }

    #[test]
    fn old_schema_with_wrong_user_version_is_reset_to_the_fresh_schema() {
        let dir = std::env::temp_dir().join(format!("ijd_db_reset_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("old.db");
        {
            // What an old PC/Room database looks like: old tables, no
            // user_version, rows that must not survive the fresh-schema reset.
            let conn = rusqlite::Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE dictionary_meta (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     name TEXT NOT NULL,
                     priority INTEGER NOT NULL DEFAULT 0,
                     enabled INTEGER NOT NULL DEFAULT 1
                 );
                 CREATE TABLE dictionary (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     kanji TEXT NOT NULL,
                     reading TEXT NOT NULL,
                     definitions TEXT NOT NULL DEFAULT '',
                     rules TEXT NOT NULL DEFAULT '',
                     popularity INTEGER NOT NULL DEFAULT 0,
                     dictionary_id INTEGER NOT NULL
                 );
                 INSERT INTO dictionary_meta (name, priority) VALUES ('KANJIDIC [old]', 0);
                 INSERT INTO dictionary (kanji, reading, dictionary_id) VALUES ('食', 'しょく', 1);",
            )
            .unwrap();
        }

        let db = DictionaryDatabase::open(&path).unwrap();
        assert!(
            db.get_all_dictionaries().unwrap().is_empty(),
            "a mismatched schema is dropped, not migrated"
        );
        assert_eq!(db.get_entry_count().unwrap(), 0);

        // Fresh schema supports every unified table.
        let did = db
            .insert_dictionary_with("Ask", 0, false, Some("ask"))
            .unwrap();
        db.insert_entries_with_gloss(
            &[DictionaryEntry::new(
                "食".into(),
                "しょく".into(),
                r#"["eat"]"#.into(),
                String::new(),
                0,
                did,
            )],
            true,
        )
        .unwrap();
        assert_eq!(db.find_by_definition_fts("eat*", 10).unwrap().len(), 1);
        assert!(db
            .insert_bookmark("食", "しょく", "Ask", "eat", 1)
            .unwrap());

        let version: i64 = rusqlite::Connection::open(&path)
            .unwrap()
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
    }

    #[test]
    fn schema_version_mismatch_also_resets_a_current_versioned_database() {
        let dir = std::env::temp_dir().join(format!("ijd_db_bump_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("future.db");
        let db = DictionaryDatabase::open(&path).unwrap();
        db.insert_dictionary("Keep?", 0).unwrap();
        drop(db);
        {
            let conn = rusqlite::Connection::open(&path).unwrap();
            conn.pragma_update(None, "user_version", SCHEMA_VERSION + 1)
                .unwrap();
        }
        let db = DictionaryDatabase::open(&path).unwrap();
        assert!(db.get_all_dictionaries().unwrap().is_empty());
    }

    #[test]
    fn tags_round_trip() {
        let db = temp_db("tags");
        let did = db.insert_dictionary("Tagged", 0).unwrap();
        db.insert_tags(&[DictionaryTag {
            id: 0,
            name: "n".into(),
            category: "pos".into(),
            order: 2,
            notes: "noun".into(),
            popularity: 1,
            dictionary_id: did,
        }])
        .unwrap();
        let tags = db.get_tags_for_dictionary(did).unwrap();
        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0].name, "n");
        assert_eq!(tags[0].notes, "noun");
    }
}
