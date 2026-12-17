//! Plain owned types for the shared overlay session and its view snapshot.
//!
//! Everything here is serialisable with camelCase field names (snapshot JSON
//! matches the mobile/`jpdict-ui` JSON shape). `FormattedEntry` nodes keep
//! their core serde derives; no flattened definition strings are produced.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::lookup_core::LookupOutcome;
use crate::models::{
    BookmarkCandidate, BoundingBox, FormattedEntry, Gravity, RotatedBox,
};
use crate::overlay_font::FontFace;

// ---------------------------------------------------------------------------
// Camera / view anchors
// ---------------------------------------------------------------------------

/// Camera transform owned by the view/host and passed in for hit/gravity math.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraState {
    pub scale: f32,
    pub tx: f32,
    pub ty: f32,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            scale: 1.0,
            tx: 0.0,
            ty: 0.0,
        }
    }
}

/// A character position (`line`, `char` in the mobile JSON vocabulary).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Cursor {
    pub line: usize,
    #[serde(rename = "char")]
    pub char_idx: usize,
}

impl Cursor {
    pub fn new(line: usize, char_idx: usize) -> Self {
        Self { line, char_idx }
    }
}

/// Which overlay panel is open (`Closed` maps to JSON `null` in the snapshot).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Panel {
    #[default]
    Closed,
    Lookup,
    Alternatives,
}

impl Panel {
    pub fn as_str(&self) -> &'static str {
        match self {
            Panel::Closed => "closed",
            Panel::Lookup => "lookup",
            Panel::Alternatives => "alternatives",
        }
    }
}

/// Host-facing effects emitted by session transitions. The session never
/// touches the clipboard, DB, clipboard label or UI itself.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum Effect {
    /// No panel/layer left: close the whole overlay.
    CloseOverlay,
    /// Start a dictionary lookup for this anchor. `window` is the filtered
    /// 20-character window (U+3000 removed); `global_idx` indexes the session's
    /// active character stream. Host calls
    /// `jpdict_core::lookup::lookup_term_with_kanji(active_all_chars, global_idx,
    /// window, db, deinflector)` and feeds the outcome to
    /// [`super::OverlaySession::apply_lookup`] (or hands back the clone from
    /// [`LookupPlan::active_all_chars`]).
    RequestLookup {
        line: usize,
        #[serde(rename = "char")]
        char_idx: usize,
        token: u64,
        window: String,
        global_idx: usize,
    },
    /// Crop a preview around the anchor (alternatives/manual panel).
    RequestPreview {
        line: usize,
        #[serde(rename = "char")]
        char_idx: usize,
    },
    /// Put `value` on the clipboard (with `label` as clip description / label).
    Clipboard { value: String, label: String },
    /// Show a transient in-overlay toast.
    Toast { text: String },
    /// Persist a bookmark toggle in the host's bookmark store.
    PersistBookmark {
        candidate: BookmarkCandidate,
        saved: bool,
    },
}

/// Two-phase lookup request returned by `prepare_lookup`. When `cached` is
/// `Some`, the session has already applied it; otherwise the host runs the
/// lookup with `window`/`global_idx`/`active_all_chars` and calls
/// [`super::OverlaySession::apply_lookup`] (or `lookup_failed`) with `token`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LookupPlan {
    pub token: u64,
    pub line: usize,
    #[serde(rename = "char")]
    pub char_idx: usize,
    pub window: String,
    pub global_idx: usize,
    /// Snapshot of the global character stream for a worker thread.
    pub active_all_chars: Vec<String>,
    pub cached: Option<LookupOutcome>,
}

/// Lookup state (also serialized in the snapshot as `lookup.lookupState`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "camelCase")]
pub enum LookupState {
    #[default]
    Idle,
    Pending { token: u64 },
    Ready,
    Empty,
}

impl LookupState {
    pub fn is_loading(&self) -> bool {
        matches!(self, LookupState::Pending { .. })
    }
}

/// The last completed lookup snapshot held by the session.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LookupSnapshot {
    pub line: usize,
    #[serde(rename = "char")]
    pub char_idx: usize,
    /// Filtered 20-char window used as the cache key.
    pub window: String,
    /// Matched surface text (U+3000-filtered, expanded to `max_len`).
    pub word: String,
    pub max_len: usize,
    pub entries: Vec<FormattedEntry>,
    pub token: u64,
    pub generation: u64,
}

impl LookupSnapshot {
    /// The matched surface word (alias matching mobile's `term` vocabulary).
    pub fn term(&self) -> &str {
        &self.word
    }
}

/// Pending worker request metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PendingLookup {
    pub line: usize,
    #[serde(rename = "char")]
    pub char_idx: usize,
    pub token: u64,
    pub window: String,
    pub global_idx: usize,
}

/// Result of `toggle_bookmark`: the candidate to persist and the new state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BookmarkToggle {
    pub candidate: BookmarkCandidate,
    pub saved: bool,
}

impl BookmarkToggle {
    pub fn toast_text(&self) -> String {
        if self.saved {
            format!("Bookmarked {}", self.candidate.kanji)
        } else {
            format!("Removed {}", self.candidate.kanji)
        }
    }

    pub fn into_effects(self) -> Vec<Effect> {
        let text = self.toast_text();
        vec![
            Effect::PersistBookmark {
                candidate: self.candidate,
                saved: self.saved,
            },
            Effect::Toast { text },
        ]
    }
}

// ---------------------------------------------------------------------------
// Lookup cache (LRU, capacity 24)
// ---------------------------------------------------------------------------

/// Access-ordered LRU cache keyed by the filtered lookup window. Plain owned
/// data; no interior mutability. `peek` returns a clone without touching the
/// recency order, `get` touches the entry.
#[derive(Clone, Debug, Default)]
pub struct LookupCache {
    entries: Vec<(String, LookupOutcome)>,
    capacity: usize,
}

impl LookupCache {
    pub const DEFAULT_CAPACITY: usize = 24;

    pub fn new(capacity: usize) -> Self {
        Self {
            entries: Vec::new(),
            capacity,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, window: &str) -> bool {
        self.entries.iter().any(|(key, _)| key == window)
    }

    /// Read without updating recency order.
    pub fn peek(&self, window: &str) -> Option<LookupOutcome> {
        self.entries
            .iter()
            .find(|(key, _)| key == window)
            .map(|(_, outcome)| outcome.clone())
    }

    /// Read and mark as most-recently used.
    pub fn get(&mut self, window: &str) -> Option<LookupOutcome> {
        let position = self.entries.iter().position(|(key, _)| key == window)?;
        let entry = self.entries.remove(position);
        let outcome = entry.1.clone();
        self.entries.push(entry);
        Some(outcome)
    }

    pub fn put(&mut self, window: impl Into<String>, outcome: LookupOutcome) {
        let window = window.into();
        if self.capacity == 0 {
            return;
        }
        if let Some(position) = self.entries.iter().position(|(key, _)| *key == window) {
            self.entries.remove(position);
        }
        self.entries.push((window, outcome));
        while self.entries.len() > self.capacity {
            self.entries.remove(0);
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Windows ordered oldest to newest (for tests / diagnostics).
    pub fn windows(&self) -> Vec<&str> {
        self.entries.iter().map(|(key, _)| key.as_str()).collect()
    }
}

// ---------------------------------------------------------------------------
// View snapshot (serde camelCase JSON for mobile bridge / shared Rune UI)
// ---------------------------------------------------------------------------

/// `selection` object in the JSON snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SelectionSnapshot {
    pub line: usize,
    #[serde(rename = "char")]
    pub char_idx: usize,
    pub length: usize,
}

/// One line in the JSON snapshot. `boxes` is `[left, top, right, bottom]` in
/// image pixels (mobile Rune's shape); `charBoxes` carries the typed boxes too.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SnapshotLine {
    pub index: usize,
    pub text: String,
    pub chars: Vec<String>,
    pub boxes: Vec<[f32; 4]>,
    pub char_boxes: Vec<BoundingBox>,
    pub quad: Option<RotatedBox>,
    /// Clockwise glyph rotation in degrees.
    pub tilt: f32,
    pub vertical: bool,
    pub screen_text: bool,
    pub glyph_scale: f32,
    pub char_scales: Vec<f32>,
    pub half_width: Vec<bool>,
}

/// `lookup` object in the JSON snapshot.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SnapshotLookup {
    pub line: usize,
    #[serde(rename = "char")]
    pub char_idx: usize,
    pub word: String,
    pub max_len: usize,
    pub window: String,
    pub entries: Vec<FormattedEntry>,
    /// True while a worker lookup is pending for this anchor.
    pub loading: bool,
    /// Any entry's bookmark is currently saved.
    pub bookmarked: bool,
    pub lookup_state: LookupState,
}

/// One candidate cell in `alternatives.candidates`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotCandidate {
    #[serde(rename = "char")]
    pub ch: String,
    pub selected: bool,
    /// `"head"`, `"components"`, `"variant"`, or `"lm"` (lowercase of the
    /// shared source tag).
    pub source: String,
}

/// `alternatives` object in the JSON snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SnapshotAlternatives {
    pub line: usize,
    #[serde(rename = "char")]
    pub char_idx: usize,
    /// Inline manual correction row offered (`true` for every alternatives
    /// panel, matching mobile's `showManualInput = true`).
    pub manual: bool,
    /// Whether the manual layer is focused/active (`close_layer` consumes it
    /// first).
    pub manual_active: bool,
    pub candidates: Vec<SnapshotCandidate>,
}

/// One line in `neighbors.lines`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SnapshotNeighborLine {
    pub line: usize,
    pub chars: Vec<String>,
}

/// `neighbors` object in the JSON snapshot. Lines are ordered starting at the
/// selected line (mobile Rune's strip behaviour); empty lines are omitted.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SnapshotNeighbors {
    pub lines: Vec<SnapshotNeighborLine>,
    pub selected_line: usize,
    #[serde(rename = "selectedChar")]
    pub selected_char: usize,
}

/// One frame's complete serde snapshot. JSON field names are camelCase.
///
/// ```json
/// {
///   "generation": 1, "status": "", "progress": null, "loading": false,
///   "density": 1.0, "statusBarHeight": 0.0,
///   "imageWidth": 1024, "imageHeight": 768,
///   "windowWidth": 1000.0, "windowHeight": 800.0,
///   "lines": [{"index":0,"text":"食べる","chars":["食","べ","る"],
///              "boxes":[[...]],"charBoxes":[...],"quad":null,"tilt":0.0,
///              "vertical":false,"screenText":false,"glyphScale":1.0,
///              "charScales":[],"halfWidth":[false,false,false]}],
///   "lineBoxes": [...],
///   "selection": {"line":0,"char":0,"length":3},
///   "highlights": [[0,0],[0,1],[0,2]],
///   "lookup": {"line":0,"char":0,"word":"食べる","maxLen":3,"window":"食べる",
///              "entries":[/* FormattedEntry */],"loading":false,
///              "bookmarked":false,"lookupState":{"state":"ready"}},
///   "alternatives": null,
///   "neighbors": {"lines":[{"line":0,"chars":["食","べ","る"]}],
///                 "selectedLine":0,"selectedChar":0},
///   "panel": "lookup", "manualActive": false,
///   "toast": null, "showBack": false, "showDiff": false,
///   "face": "sans", "showPitch": false
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ViewSnapshot {
    pub generation: u64,
    pub status: String,
    /// `None` = unknown/indeterminate progress.
    pub progress: Option<f32>,
    pub loading: bool,
    pub density: f32,
    pub status_bar_height: f32,
    pub image_width: u32,
    pub image_height: u32,
    pub window_width: f32,
    pub window_height: f32,
    pub lines: Vec<SnapshotLine>,
    pub line_boxes: Vec<BoundingBox>,
    pub selection: Option<SelectionSnapshot>,
    pub highlights: Vec<(usize, usize)>,
    pub lookup: Option<SnapshotLookup>,
    pub alternatives: Option<SnapshotAlternatives>,
    pub neighbors: Option<SnapshotNeighbors>,
    /// `null`, `"lookup"`, or `"alternatives"`.
    pub panel: Option<Panel>,
    pub manual_active: bool,
    pub toast: Option<String>,
    pub show_back: bool,
    pub show_diff: bool,
    /// `"sans"` or `"serif"`.
    pub face: FontFace,
    pub show_pitch: bool,
    /// Screenshot opacity under the overlay scrim (`0..=1`).
    pub overlay_screenshot_alpha: f32,
}

impl Default for ViewSnapshot {
    fn default() -> Self {
        Self {
            generation: 0,
            status: String::new(),
            progress: None,
            loading: false,
            density: 1.0,
            status_bar_height: 0.0,
            image_width: 0,
            image_height: 0,
            window_width: 0.0,
            window_height: 0.0,
            lines: Vec::new(),
            line_boxes: Vec::new(),
            selection: None,
            highlights: Vec::new(),
            lookup: None,
            alternatives: None,
            neighbors: None,
            panel: None,
            manual_active: false,
            toast: None,
            show_back: false,
            show_diff: false,
            face: FontFace::Sans,
            show_pitch: false,
            overlay_screenshot_alpha: 0.86,
        }
    }
}

/// Optional convenience: the snapshot's JSON string.
pub fn snapshot_json(snapshot: &ViewSnapshot) -> String {
    serde_json::to_string(snapshot).unwrap_or_else(|_| "{}".to_string())
}

/// Gravity fields exposed for hosts/tests (`Gravity` itself lives in models).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct GravityState {
    pub landscape: GravityOption,
    pub portrait: GravityOption,
}

/// Serialisable wrapper because `models::Gravity` has no Default for serde
/// structs that want one; value mirrors `models::Gravity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GravityOption {
    Start,
    End,
    Top,
    Bottom,
}

impl Default for GravityOption {
    fn default() -> Self {
        GravityOption::Start
    }
}

impl From<Gravity> for GravityOption {
    fn from(value: Gravity) -> Self {
        match value {
            Gravity::Start => GravityOption::Start,
            Gravity::End => GravityOption::End,
            Gravity::Top => GravityOption::Top,
            Gravity::Bottom => GravityOption::Bottom,
        }
    }
}

/// Convenience conversions for history/debug snapshots.
pub type OverrideMap = BTreeMap<i32, (char, f32)>;
