//! Shared pure overlay session state machine.
//!
//! Owns the page/session state for the OCR/accessibility overlay used by both
//! the desktop viewer and Android: installed lines with full geometry and
//! overrides, cursor/selection/highlights, the panel state, the LRU(24)
//! filtered-window lookup cache, two-phase lookup preparation/application,
//! alternatives/OOV/variant/gap candidates, lazy nav graph + same-line
//! fallback, gravity, re-fit, bookmark toggles and the serde view snapshot.
//!
//! No UI, DB, clipboard, network or file ownership lives here. Hosts pass a
//! [`CameraState`] for geometry/hit tests, run DB lookups off-thread and feed
//! the owned [`LookupOutcome`](crate::lookup_core::LookupOutcome) back through
//! [`OverlaySession::apply_lookup`] (or use the db-feature convenience
//! [`OverlaySession::lookup_now`]). State is plain owned data with `Arc`
//! candidate tables, so it is `Send + Sync` where the tables are.

mod types;

pub use types::*;

use std::sync::Arc;

use crate::lookup_core::{following_text, matched_term_at, LookupOutcome};
use crate::models::{
    AlternativeChar, AlternativesUiState, BookmarkCandidate, BoundingBox, FormattedEntry,
    GamepadAction, Gravity, LineResult, NeighborChar, NeighborLine, GAP_CHAR,
};
use crate::nav_graph::NavGraph;
use crate::overlay::copy_targets::{self, CopyTarget};
use crate::overlay::gamepad::{alternatives_delta, navigate_direction};
use crate::overlay::glyph::{glyph_hit_rect_image, nearest_glyph};
use crate::overlay::image_refit::Refit;
use crate::overlay::refit_rotated_box;
use crate::overlay_font::FontFace;
use crate::util::char_lm::CharLm;
use crate::util::deinflector::Deinflector;
use crate::util::gap_candidates;
use crate::util::japanese::is_half_width;
use crate::util::kanji_variants::KanjiVariantTable;
use crate::util::oov_candidates::OovCandidates;
use crate::util::oov_suggestions::{self, Source};

/// Maximum character boxes the lazy nav graph will build. Pages below 5 or
/// above this count leave `nav_graph` as `None` and degrade to the same-line
/// left/right fallback (mobile `MAX_NAV_BOXES` DoS guard, inclusive cap).
pub const MAX_NAV_BOXES: usize = 20_000;
/// Minimum boxes for a nav graph; smaller pages use the same-line fallback.
pub const MIN_NAV_BOXES: usize = 5;
/// The tap path's filtered search window length (`following_text`).
pub const LOOKUP_WINDOW: usize = 20;
/// LRU capacity for formatted tap-path lookup outcomes.
pub const LOOKUP_CACHE_SIZE: usize = 24;

/// Owned overlay session state. See module docs.
pub struct OverlaySession {
    // ── geometry / content ────────────────────────────────────────────────
    pub lines: Vec<LineResult>,
    /// Detected line boxes (display borders / hit regions that are not lines).
    pub line_boxes: Vec<BoundingBox>,
    pub img_w: u32,
    pub img_h: u32,
    pub window_w: f32,
    pub window_h: f32,

    // ── derived page-wide streams ──────────────────────────────────────────
    pub active_all_chars: Vec<String>,
    pub active_all_alternatives: Vec<Vec<(char, f32)>>,

    // ── cursor / selection ────────────────────────────────────────────────
    pub cursor: Option<Cursor>,
    pub selection_len: usize,
    pub highlights: Vec<(usize, usize)>,
    pub is_controller_navigation: bool,
    pub last_landscape_gravity: Gravity,
    pub last_portrait_gravity: Gravity,

    // ── panels / anchors ──────────────────────────────────────────────────
    pub panel: Panel,
    pub alternatives_anchor: Option<Cursor>,
    /// True when the inline manual correction row is active; `close_layer`
    /// consumes this layer first.
    pub manual_active: bool,

    // ── lookup state / cache ──────────────────────────────────────────────
    pub lookup_cache: LookupCache,
    pub current_lookup: Option<LookupSnapshot>,
    pub lookup_state: LookupState,
    pub lookup_token: u64,
    pub pending_lookup: Option<PendingLookup>,
    pub generation: u64,

    // ── navigation ────────────────────────────────────────────────────────
    pub nav_graph: Option<NavGraph>,
    pub nav_positions: Vec<(f32, f32)>,
    pub nav_dirty: bool,
    /// Cumulative derived-global rebuild count (one per page install/edit/refit).
    pub global_data_updates: u64,
    /// Cumulative nav-graph build attempts (lazy; one per dirty build).
    pub nav_graph_builds: u64,

    // ── shared candidate tables (read-only, Arc-shared) ───────────────────
    pub char_lm: Option<Arc<CharLm>>,
    pub oov_candidates: Option<Arc<OovCandidates>>,
    pub kanji_variants: Option<Arc<KanjiVariantTable>>,
    pub deinflector: Option<Arc<Deinflector>>,

    // ── view-facing status / settings snapshot inputs ─────────────────────
    pub status: String,
    pub progress: Option<f32>,
    pub loading: bool,
    pub toast: Option<String>,
    pub show_back: bool,
    pub show_diff: bool,
    pub face: FontFace,
    pub show_pitch: bool,
    pub overlay_screenshot_alpha: f32,
    pub density: f32,
    pub status_bar_height: f32,
}

impl Default for OverlaySession {
    fn default() -> Self {
        Self::new(0, 0, 0.0, 0.0)
    }
}

impl OverlaySession {
    /// Create an empty session for an `img_w` × `img_h` image in a
    /// `window_w` × `window_h` window (window units / points).
    pub fn new(img_w: u32, img_h: u32, window_w: f32, window_h: f32) -> Self {
        Self {
            lines: Vec::new(),
            line_boxes: Vec::new(),
            img_w,
            img_h,
            window_w,
            window_h,
            active_all_chars: Vec::new(),
            active_all_alternatives: Vec::new(),
            cursor: None,
            selection_len: 0,
            highlights: Vec::new(),
            is_controller_navigation: false,
            last_landscape_gravity: Gravity::Start,
            last_portrait_gravity: Gravity::Top,
            panel: Panel::Closed,
            alternatives_anchor: None,
            manual_active: false,
            lookup_cache: LookupCache::new(LOOKUP_CACHE_SIZE),
            current_lookup: None,
            lookup_state: LookupState::Idle,
            lookup_token: 0,
            pending_lookup: None,
            generation: 0,
            nav_graph: None,
            nav_positions: Vec::new(),
            nav_dirty: true,
            global_data_updates: 0,
            nav_graph_builds: 0,
            char_lm: None,
            oov_candidates: None,
            kanji_variants: None,
            deinflector: None,
            status: String::new(),
            progress: None,
            loading: false,
            toast: None,
            show_back: false,
            show_diff: false,
            face: FontFace::Sans,
            show_pitch: false,
            overlay_screenshot_alpha: 0.86,
            density: 1.0,
            status_bar_height: 0.0,
        }
    }

    // ---------------------------------------------------------------------
    // Configuration / candidate tables
    // ---------------------------------------------------------------------

    pub fn set_window(&mut self, width: f32, height: f32) {
        self.window_w = width;
        self.window_h = height;
    }

    pub fn set_image_size(&mut self, width: u32, height: u32) {
        self.img_w = width;
        self.img_h = height;
    }

    /// Screenshot opacity under the overlay scrim (`0..=1`).
    pub fn set_overlay_screenshot_alpha(&mut self, alpha: f32) {
        if alpha.is_finite() {
            self.overlay_screenshot_alpha = alpha.clamp(0.0, 1.0);
        }
    }

    pub fn install_char_lm(&mut self, lm: Option<Arc<CharLm>>) {
        self.char_lm = lm;
    }

    pub fn install_oov_candidates(&mut self, oov: Option<Arc<OovCandidates>>) {
        self.oov_candidates = oov;
    }

    pub fn install_kanji_variants(&mut self, variants: Option<Arc<KanjiVariantTable>>) {
        self.kanji_variants = variants;
    }

    pub fn install_deinflector(&mut self, deinflector: Option<Arc<Deinflector>>) {
        self.deinflector = deinflector;
    }

    // ---------------------------------------------------------------------
    // Page install / derived globals
    // ---------------------------------------------------------------------

    /// Install a complete page. Clears cursor/selection/panel/current lookup,
    /// invalidates pending worker tokens, resets the lookup cache, bumps the
    /// session generation and rebuilds the page-global streams once. The nav
    /// graph is marked dirty and built lazily on first navigation.
    pub fn set_lines(&mut self, lines: Vec<LineResult>, line_boxes: Vec<BoundingBox>) {
        self.lines = lines;
        self.line_boxes = line_boxes;
        self.cursor = None;
        self.selection_len = 0;
        self.highlights.clear();
        self.is_controller_navigation = false;
        self.panel = Panel::Closed;
        self.alternatives_anchor = None;
        self.manual_active = false;
        self.current_lookup = None;
        self.pending_lookup = None;
        self.lookup_state = LookupState::Idle;
        self.lookup_token = self.lookup_token.wrapping_add(1);
        self.lookup_cache.clear();
        self.generation = self.generation.wrapping_add(1);
        self.refresh_global_data();
    }

    /// Rebuild page-wide char/alternative streams and mark the nav graph
    /// dirty (counted once per call, like mobile `updateGlobalData`).
    pub fn update_global_data(&mut self) {
        self.refresh_global_data();
    }

    fn refresh_global_data(&mut self) {
        self.global_data_updates = self.global_data_updates.wrapping_add(1);
        self.active_all_chars.clear();
        self.active_all_alternatives.clear();
        for line in &self.lines {
            self.active_all_chars
                .extend(line.text.chars().map(|c| c.to_string()));
            self.active_all_alternatives
                .extend(line.alternatives.iter().cloned());
        }
        self.nav_graph = None;
        self.nav_positions.clear();
        self.nav_dirty = true;
    }

    pub fn active_chars(&self) -> &[String] {
        &self.active_all_chars
    }

    pub fn get_global_idx(&self, line_idx: usize, char_idx: usize) -> usize {
        self.lines
            .iter()
            .take(line_idx)
            .map(|line| line.text.chars().count())
            .sum::<usize>()
            + char_idx
    }

    pub fn get_coords_from_global_idx(&self, global_idx: usize) -> Option<(usize, usize)> {
        let mut count = 0usize;
        for (line_idx, line) in self.lines.iter().enumerate() {
            let line_len = line.text.chars().count();
            if global_idx < count + line_len {
                return Some((line_idx, global_idx - count));
            }
            count += line_len;
        }
        None
    }

    // ---------------------------------------------------------------------
    // Cursor / selection
    // ---------------------------------------------------------------------

    pub fn current_cursor(&self) -> Option<(usize, usize)> {
        self.cursor.map(|c| (c.line, c.char_idx))
    }

    /// If no valid cursor is anchored, pick the first non-empty line's first
    /// character.
    pub fn ensure_cursor_position(&mut self) {
        let valid = self.cursor.is_some_and(|cursor| {
            self.lines.get(cursor.line).is_some_and(|line| {
                cursor.char_idx < line.text.chars().count()
            })
        });
        if valid {
            return;
        }
        for (line_idx, line) in self.lines.iter().enumerate() {
            if !line.text.is_empty() {
                let cursor = Cursor::new(line_idx, 0);
                self.cursor = Some(cursor);
                self.selection_len = 1;
                self.update_highlight_coords(line_idx, 0, 1);
                return;
            }
        }
    }

    /// Alias kept for the controller vocabulary.
    pub fn ensure_cursor(&mut self) {
        self.ensure_cursor_position();
    }

    /// Set the cursor without opening a panel or running a lookup.
    pub fn set_cursor(&mut self, line_idx: usize, char_idx: usize) -> bool {
        let Some(line) = self.lines.get(line_idx) else {
            return false;
        };
        if char_idx >= line.text.chars().count() {
            return false;
        }
        self.cursor = Some(Cursor::new(line_idx, char_idx));
        self.selection_len = 1;
        self.update_highlight_coords(line_idx, char_idx, 1);
        true
    }

    /// Highlight coordinates for the current selection, page order.
    pub fn highlight_coords(&self) -> &[(usize, usize)] {
        &self.highlights
    }

    pub fn update_highlight_coords(&mut self, line_idx: usize, char_idx: usize, word_length: usize) {
        self.highlights.clear();
        self.highlights.push((line_idx, char_idx));
        let global_idx = self.get_global_idx(line_idx, char_idx);
        for i in 1..word_length.max(1) {
            if let Some(coords) = self.get_coords_from_global_idx(global_idx + i) {
                self.highlights.push(coords);
            }
        }
    }

    /// Keyboard/Rune simple cursor movement (line vertical, char horizontal),
    /// then tap semantics at the new cursor (opens the lookup or alternatives
    /// for a blank). Returns the effects from that tap.
    pub fn move_selection(&mut self, dx: i32, dy: i32) -> Vec<Effect> {
        if self.lines.is_empty() {
            return Vec::new();
        }
        if self.current_cursor().is_none() {
            self.ensure_cursor_position();
        }
        let Some(cursor) = self.cursor else {
            return Vec::new();
        };
        let mut pos = cursor.line.min(self.lines.len() - 1) as i32;
        if dy != 0 {
            pos = (pos + dy).clamp(0, self.lines.len() as i32 - 1);
        }
        let line_idx = pos as usize;
        let char_count = self.lines[line_idx].text.chars().count();
        if char_count == 0 {
            return Vec::new();
        }
        let mut ch = cursor.char_idx as i32;
        if dx != 0 {
            ch += dx;
        }
        ch = ch.clamp(0, char_count as i32 - 1);
        self.tap_glyph(line_idx, ch as usize)
    }

    // ---------------------------------------------------------------------
    // Taps / panels
    // ---------------------------------------------------------------------

    pub fn is_blank_at(&self, line_idx: usize, char_idx: usize) -> bool {
        self.lines
            .get(line_idx)
            .and_then(|line| line.text.chars().nth(char_idx))
            == Some(GAP_CHAR)
    }

    /// Tap a glyph: select it and open the lookup panel, or route a blank to
    /// the alternatives panel. On a cache hit the cached outcome is applied
    /// immediately (no effect); otherwise emits [`Effect::RequestLookup`].
    pub fn tap_glyph(&mut self, line_idx: usize, char_idx: usize) -> Vec<Effect> {
        let Some(ch) = self
            .lines
            .get(line_idx)
            .and_then(|line| line.text.chars().nth(char_idx))
        else {
            return Vec::new();
        };
        if ch == GAP_CHAR {
            return self.open_alternatives(line_idx, char_idx);
        }
        match self.prepare_lookup(line_idx, char_idx) {
            Some(plan) if plan.cached.is_none() => vec![Effect::RequestLookup {
                line: line_idx,
                char_idx,
                token: plan.token,
                window: plan.window,
                global_idx: plan.global_idx,
            }],
            _ => Vec::new(),
        }
    }

    /// Tap on empty space / system back: close one layer (manual → alternatives
    /// → lookup → overlay). Returns `[Effect::CloseOverlay]` only when nothing
    /// was open.
    pub fn tap_outside(&mut self) -> Vec<Effect> {
        self.close_layer()
    }

    /// Close one layer with back/escape semantics (may emit `CloseOverlay`).
    pub fn close_layer(&mut self) -> Vec<Effect> {
        if self.manual_active {
            self.manual_active = false;
            return Vec::new();
        }
        match self.panel {
            Panel::Alternatives => {
                self.panel = Panel::Lookup;
                self.alternatives_anchor = None;
                Vec::new()
            }
            Panel::Lookup => {
                self.close_lookup_panel();
                Vec::new()
            }
            Panel::Closed => vec![Effect::CloseOverlay],
        }
    }

    /// Close one panel layer without closing the overlay: alternatives →
    /// lookup, lookup → closed, manual → inactive. When already closed this is
    /// a no-op (unlike [`Self::close_layer`]).
    pub fn close_panel(&mut self) -> Vec<Effect> {
        if self.manual_active {
            self.manual_active = false;
            return Vec::new();
        }
        match self.panel {
            Panel::Alternatives => {
                self.panel = Panel::Lookup;
                self.alternatives_anchor = None;
                Vec::new()
            }
            Panel::Lookup => {
                self.close_lookup_panel();
                Vec::new()
            }
            Panel::Closed => Vec::new(),
        }
    }

    fn close_lookup_panel(&mut self) {
        self.panel = Panel::Closed;
        self.alternatives_anchor = None;
        self.manual_active = false;
        self.pending_lookup = None;
        self.current_lookup = None;
        self.lookup_state = LookupState::Idle;
        self.lookup_token = self.lookup_token.wrapping_add(1);
        self.selection_len = 1;
        if let Some(cursor) = self.cursor {
            self.update_highlight_coords(cursor.line, cursor.char_idx, 1);
        }
    }

    /// Open the alternatives panel for a glyph (blank or regular). Emits a
    /// preview crop request. Cancels an in-flight lookup for another anchor;
    /// keeps the completed lookup when it is for the same anchor so closing the
    /// alternatives panel returns to that lookup.
    pub fn open_alternatives(&mut self, line_idx: usize, char_idx: usize) -> Vec<Effect> {
        let Some(line) = self.lines.get(line_idx) else {
            return Vec::new();
        };
        if char_idx >= line.text.chars().count() {
            return Vec::new();
        }
        let anchor = Cursor::new(line_idx, char_idx);
        self.cursor = Some(anchor);
        self.selection_len = 1;
        self.update_highlight_coords(line_idx, char_idx, 1);
        self.panel = Panel::Alternatives;
        self.alternatives_anchor = Some(anchor);
        self.manual_active = false;
        if self.pending_lookup.is_some() || self.lookup_state.is_loading() {
            self.pending_lookup = None;
            self.lookup_state = LookupState::Idle;
            self.lookup_token = self.lookup_token.wrapping_add(1);
        }
        if let Some(cur) = &self.current_lookup {
            if cur.line != line_idx || cur.char_idx != char_idx {
                self.current_lookup = None;
                if !matches!(self.lookup_state, LookupState::Idle) {
                    self.lookup_state = LookupState::Idle;
                }
            }
        }
        vec![Effect::RequestPreview {
            line: line_idx,
            char_idx,
        }]
    }

    /// Focus the inline manual correction row (opening the alternatives panel
    /// for the current cursor if needed).
    pub fn open_manual(&mut self) -> Vec<Effect> {
        let anchor = self.alternatives_anchor.or(self.cursor);
        let Some(anchor) = anchor else {
            return Vec::new();
        };
        let mut effects = Vec::new();
        if self.panel != Panel::Alternatives || self.alternatives_anchor.is_none() {
            effects = self.open_alternatives(anchor.line, anchor.char_idx);
        }
        self.manual_active = true;
        effects
    }

    pub fn close_manual(&mut self) -> Vec<Effect> {
        self.manual_active = false;
        Vec::new()
    }

    pub fn set_manual_active(&mut self, active: bool) {
        self.manual_active = active;
    }

    // ---------------------------------------------------------------------
    // Alternatives / candidates
    // ---------------------------------------------------------------------

    /// Candidates for the alternatives panel. With `None` arguments uses the
    /// alternatives anchor (then cursor). Always carries
    /// `show_manual_input = true`.
    pub fn alternatives_ui_state(
        &self,
        line: Option<usize>,
        char_idx: Option<usize>,
    ) -> Option<AlternativesUiState> {
        let fallback = self.alternatives_anchor.or(self.cursor);
        let line_idx = line
            .or_else(|| fallback.map(|c| c.line))
            .unwrap_or(0);
        let char_idx = char_idx
            .or_else(|| {
                fallback.and_then(|c| (c.line == line_idx).then_some(c.char_idx))
            })
            .unwrap_or(0);
        let candidates = self.alternatives_candidates(line_idx, char_idx)?;
        Some(AlternativesUiState {
            candidates,
            show_manual_input: true,
        })
    }

    fn alternatives_candidates(
        &self,
        line_idx: usize,
        char_idx: usize,
    ) -> Option<Vec<AlternativeChar>> {
        let line = self.lines.get(line_idx)?;
        let current_char = line.text.chars().nth(char_idx)?;

        // Blank path: always checked before the alternatives table because the
        // table carries a placeholder entry for blank gaps.
        if current_char == GAP_CHAR {
            let context = gap_candidates::context_before(&line.text, char_idx);
            let lm = self.char_lm.as_deref();
            let mut ranked = gap_candidates::generate(
                &line.raw_alternatives,
                gap_candidates::MAX,
                lm,
                &context,
            );
            if ranked.is_empty() {
                ranked = gap_candidates::fallback(gap_candidates::MAX, lm, &context);
            }
            let mut candidates = Vec::with_capacity(ranked.len() + 1);
            candidates.push(AlternativeChar {
                char: GAP_CHAR,
                is_selected: true,
                source: Source::Head,
            });
            let ranked_source = if lm.is_some() { Source::Lm } else { Source::Head };
            candidates.extend(ranked.into_iter().map(|ch| AlternativeChar {
                char: ch,
                is_selected: false,
                source: ranked_source,
            }));
            return Some(candidates);
        }

        let alts = line.alternatives.get(char_idx)?;
        let head: Vec<char> = alts.iter().take(15).map(|(ch, _)| *ch).collect();
        let oov = self.oov_candidates.as_deref();
        let variants = self.kanji_variants.as_deref();
        let assembled = oov_suggestions::assemble(current_char, &head, oov, &|ch| {
            variants
                .map(|table| table.obsolete_forms_of(ch))
                .unwrap_or_default()
        });
        Some(
            assembled
                .into_iter()
                .map(|s| AlternativeChar {
                    char: s.ch,
                    is_selected: s.ch == current_char,
                    source: s.source,
                })
                .collect(),
        )
    }

    /// Neighbour strip lines in page order; the selected cursor char is marked.
    pub fn neighbor_ui_state(&self) -> Vec<NeighborLine> {
        self.lines
            .iter()
            .enumerate()
            .map(|(line_idx, line)| NeighborLine {
                chars: line
                    .text
                    .chars()
                    .enumerate()
                    .map(|(char_idx, ch)| NeighborChar {
                        text: ch.to_string(),
                        is_selected: self.cursor
                            == Some(Cursor::new(line_idx, char_idx)),
                        char_idx,
                    })
                    .collect(),
                line_idx,
            })
            .collect()
    }

    // ---------------------------------------------------------------------
    // Editing / alternatives selection
    // ---------------------------------------------------------------------

    /// Apply a character correction: writes the new character, records the
    /// override, re-ranks a filled blank's alternative list, marks the nav
    /// graph dirty and re-runs lookup at the anchor (emitting `RequestLookup`
    /// on a cache miss).
    pub fn update_character(
        &mut self,
        line_idx: usize,
        char_idx: usize,
        new_char: char,
    ) -> Vec<Effect> {
        let Some(line) = self.lines.get_mut(line_idx) else {
            return Vec::new();
        };
        let Some(old_char) = line.set_char_at(char_idx, new_char) else {
            return Vec::new();
        };
        line.overrides
            .insert(char_idx as i32, (new_char, 1.0));

        if old_char == GAP_CHAR {
            let context = gap_candidates::context_before(&line.text, char_idx);
            let lm = self.char_lm.as_deref();
            let mut ranked = gap_candidates::generate(
                &line.raw_alternatives,
                gap_candidates::MAX,
                lm,
                &context,
            );
            if ranked.is_empty() {
                ranked = gap_candidates::fallback(gap_candidates::MAX, lm, &context);
            }
            if let Some(entry) = line.alternatives.get_mut(char_idx) {
                let mut out = Vec::with_capacity(ranked.len() + 1);
                out.push((GAP_CHAR, 0.0));
                out.extend(ranked.into_iter().map(|c| (c, 0.0)));
                *entry = out;
            }
        }

        self.refresh_global_data();
        self.pending_lookup = None;
        self.lookup_token = self.lookup_token.wrapping_add(1);
        self.current_lookup = None;
        self.lookup_state = LookupState::Idle;
        self.alternatives_anchor = None;
        self.manual_active = false;
        self.panel = Panel::Lookup;

        match self.prepare_lookup(line_idx, char_idx) {
            Some(plan) if plan.cached.is_none() => vec![Effect::RequestLookup {
                line: line_idx,
                char_idx,
                token: plan.token,
                window: plan.window,
                global_idx: plan.global_idx,
            }],
            _ => Vec::new(),
        }
    }

    /// Select a candidate for the alternatives anchor. Selecting the already
    /// current character just returns to the lookup panel; otherwise applies
    /// [`Self::update_character`].
    pub fn select_alternative(&mut self, ch: char) -> Vec<Effect> {
        let Some(anchor) = self.alternatives_anchor.or(self.cursor) else {
            return Vec::new();
        };
        let Some(line) = self.lines.get(anchor.line) else {
            return Vec::new();
        };
        let Some(current) = line.text.chars().nth(anchor.char_idx) else {
            return Vec::new();
        };
        if current == ch {
            self.panel = Panel::Lookup;
            self.alternatives_anchor = None;
            self.manual_active = false;
            return Vec::new();
        }
        self.update_character(anchor.line, anchor.char_idx, ch)
    }

    /// Next/previous assembled candidate character for the open alternatives
    /// anchor. Landscape uses the vertical gamepad axis, portrait horizontal.
    /// Returns the newly selected character without mutating; call
    /// [`Self::select_alternative`] (or [`Self::navigate_alternatives_apply`])
    /// to apply it.
    pub fn navigate_alternatives(
        &mut self,
        dir: GamepadAction,
        landscape: bool,
    ) -> Option<char> {
        let diff = alternatives_delta(dir, landscape);
        if diff == 0 {
            return None;
        }
        let anchor = self.alternatives_anchor.or(self.cursor)?;
        let line = self.lines.get(anchor.line)?;
        let current = line.text.chars().nth(anchor.char_idx)?;
        let ui = self.alternatives_ui_state(Some(anchor.line), Some(anchor.char_idx))?;
        let candidates: Vec<char> = ui.candidates.iter().map(|c| c.char).collect();
        let current_index = candidates.iter().position(|c| *c == current)?;
        let new_index = (current_index as i32 + diff).clamp(0, candidates.len() as i32 - 1) as usize;
        if new_index != current_index {
            Some(candidates[new_index])
        } else {
            None
        }
    }

    /// Navigate and apply the newly selected candidate in one call.
    pub fn navigate_alternatives_apply(
        &mut self,
        dir: GamepadAction,
        landscape: bool,
    ) -> Vec<Effect> {
        match self.navigate_alternatives(dir, landscape) {
            Some(ch) => self.select_alternative(ch),
            None => Vec::new(),
        }
    }

    // ---------------------------------------------------------------------
    // Two-phase lookup / cache
    // ---------------------------------------------------------------------

    /// The filtered 20-character lookup window and global start index for an
    /// anchor (`following_text` strips U+3000). `None` when invalid/empty.
    pub fn lookup_window(&self, line_idx: usize, char_idx: usize) -> Option<(String, usize)> {
        let line = self.lines.get(line_idx)?;
        if char_idx >= line.text.chars().count() {
            return None;
        }
        let global_idx = self.get_global_idx(line_idx, char_idx);
        if global_idx >= self.active_all_chars.len() {
            return None;
        }
        let window = following_text(&self.active_all_chars, global_idx);
        if window.is_empty() {
            return None;
        }
        Some((window, global_idx))
    }

    /// Peek at a cached outcome by filtered window without changing LRU order
    /// and without touching a database.
    pub fn lookup_cache_peek(&self, window: &str) -> Option<LookupOutcome> {
        self.lookup_cache.peek(window)
    }

    pub fn lookup_cache_len(&self) -> usize {
        self.lookup_cache.len()
    }

    pub fn lookup_cache_put(&mut self, window: impl Into<String>, outcome: LookupOutcome) {
        self.lookup_cache.put(window, outcome);
    }

    /// Drop all cached formatted outcomes (after bookmark/dictionary changes).
    pub fn invalidate_lookup_cache(&mut self) {
        self.lookup_cache.clear();
    }

    fn anchor_glyph(&mut self, line_idx: usize, char_idx: usize) {
        self.cursor = Some(Cursor::new(line_idx, char_idx));
        self.selection_len = 1;
        self.update_highlight_coords(line_idx, char_idx, 1);
        self.panel = Panel::Lookup;
        self.alternatives_anchor = None;
        self.manual_active = false;
    }

    /// First phase of a lookup: anchor the glyph, compute the filtered window,
    /// check the cache (cache hits apply immediately and come back as
    /// `cached: Some`), otherwise allocate a token, mark the lookup pending and
    /// return the plan for the host worker. Idempotent while the same pending
    /// request is in flight.
    pub fn prepare_lookup(&mut self, line_idx: usize, char_idx: usize) -> Option<LookupPlan> {
        let line = self.lines.get(line_idx)?;
        let chars: Vec<char> = line.text.chars().collect();
        let current_char = *chars.get(char_idx)?;
        if current_char == GAP_CHAR {
            return None;
        }
        self.anchor_glyph(line_idx, char_idx);

        let global_idx = self.get_global_idx(line_idx, char_idx);
        let window = if current_char == '\u{3000}' || global_idx >= self.active_all_chars.len() {
            String::new()
        } else {
            following_text(&self.active_all_chars, global_idx)
        };
        if window.is_empty() {
            self.pending_lookup = None;
            self.current_lookup = None;
            self.lookup_state = LookupState::Empty;
            self.lookup_token = self.lookup_token.wrapping_add(1);
            self.selection_len = 1;
            self.update_highlight_coords(line_idx, char_idx, 1);
            return None;
        }

        if let Some(pending) = &self.pending_lookup {
            let same_pending = pending.line == line_idx
                && pending.char_idx == char_idx
                && pending.window == window
                && matches!(self.lookup_state, LookupState::Pending { token } if token == pending.token);
            if same_pending {
                return Some(LookupPlan {
                    token: pending.token,
                    line: line_idx,
                    char_idx,
                    window,
                    global_idx,
                    active_all_chars: self.active_all_chars.clone(),
                    cached: None,
                });
            }
        }

        self.lookup_token = self.lookup_token.wrapping_add(1);
        let token = self.lookup_token;

        if let Some(outcome) = self.lookup_cache.get(&window) {
            self.apply_outcome_locked(
                line_idx,
                char_idx,
                global_idx,
                &window,
                token,
                outcome.clone(),
                false,
            );
            return Some(LookupPlan {
                token,
                line: line_idx,
                char_idx,
                window,
                global_idx,
                active_all_chars: self.active_all_chars.clone(),
                cached: Some(outcome),
            });
        }

        self.current_lookup = None;
        self.pending_lookup = Some(PendingLookup {
            line: line_idx,
            char_idx,
            token,
            window: window.clone(),
            global_idx,
        });
        self.lookup_state = LookupState::Pending { token };
        self.selection_len = 1;
        self.update_highlight_coords(line_idx, char_idx, 1);
        Some(LookupPlan {
            token,
            line: line_idx,
            char_idx,
            window,
            global_idx,
            active_all_chars: self.active_all_chars.clone(),
            cached: None,
        })
    }

    /// Second phase: apply a worker lookup outcome if `token` is still current
    /// (stale results after a new tap/edit/page install are ignored). Caches
    /// the outcome (including an empty outcome) under its filtered window and
    /// updates selection length/highlights to the expanded `max_len`.
    pub fn apply_lookup(
        &mut self,
        line_idx: usize,
        char_idx: usize,
        token: u64,
        outcome: LookupOutcome,
    ) -> Vec<Effect> {
        let valid_anchor = self
            .lines
            .get(line_idx)
            .is_some_and(|line| char_idx < line.text.chars().count());
        if !valid_anchor {
            return Vec::new();
        }
        if let Some(pending) = self.pending_lookup.clone() {
            if pending.token == token && pending.line == line_idx && pending.char_idx == char_idx {
                self.pending_lookup = None;
                self.lookup_token = token;
                self.lookup_cache.put(pending.window.clone(), outcome.clone());
                self.apply_outcome_locked(
                    line_idx,
                    char_idx,
                    pending.global_idx,
                    &pending.window,
                    token,
                    outcome,
                    false,
                );
                return Vec::new();
            }
            return Vec::new();
        }
        // Idempotent re-apply for a cache hit that `prepare_lookup` already
        // applied (host echoed the plan's cached outcome).
        if self.lookup_token == token {
            if let Some(current) = self.current_lookup.clone() {
                if current.line == line_idx
                    && current.char_idx == char_idx
                    && matches!(self.lookup_state, LookupState::Ready | LookupState::Empty)
                {
                    let global_idx = self.get_global_idx(line_idx, char_idx);
                    self.lookup_cache.put(current.window.clone(), outcome.clone());
                    self.apply_outcome_locked(
                        line_idx,
                        char_idx,
                        global_idx,
                        &current.window,
                        token,
                        outcome,
                        false,
                    );
                }
            }
        }
        Vec::new()
    }

    /// Worker failed / returned no matches: caches a negative outcome, clears
    /// the loading state and keeps the lookup panel open with no entries.
    pub fn lookup_failed(&mut self, line_idx: usize, char_idx: usize, token: u64) -> Vec<Effect> {
        let Some(pending) = self.pending_lookup.clone() else {
            return Vec::new();
        };
        if pending.token != token || pending.line != line_idx || pending.char_idx != char_idx {
            return Vec::new();
        }
        self.pending_lookup = None;
        let outcome = LookupOutcome {
            matches: Vec::new(),
            max_len: 0,
        };
        self.lookup_cache.put(pending.window.clone(), outcome.clone());
        self.apply_outcome_locked(
            line_idx,
            char_idx,
            pending.global_idx,
            &pending.window,
            token,
            outcome,
            false,
        );
        Vec::new()
    }

    fn apply_outcome_locked(
        &mut self,
        line_idx: usize,
        char_idx: usize,
        global_idx: usize,
        window: &str,
        token: u64,
        outcome: LookupOutcome,
        put_cache: bool,
    ) {
        let word = matched_term_at(&self.active_all_chars, global_idx, outcome.max_len);
        let max_len = outcome.max_len;
        let state = if outcome.matches.is_empty() {
            LookupState::Empty
        } else {
            LookupState::Ready
        };
        if put_cache {
            self.lookup_cache.put(window, outcome.clone());
        }
        self.current_lookup = Some(LookupSnapshot {
            line: line_idx,
            char_idx,
            window: window.to_string(),
            word,
            max_len,
            entries: outcome.matches,
            token,
            generation: self.generation,
        });
        self.pending_lookup = None;
        self.lookup_state = state;
        self.lookup_token = token;
        self.cursor = Some(Cursor::new(line_idx, char_idx));
        self.panel = Panel::Lookup;
        self.alternatives_anchor = None;
        self.manual_active = false;
        self.selection_len = max_len.max(1);
        self.update_highlight_coords(line_idx, char_idx, self.selection_len);
    }

    /// Convenience synchronous lookup for desktop/tests (db feature): blank
    /// routes to alternatives, cached outcomes skip the DB, misses call the
    /// shared [`crate::lookup::lookup_term_with_kanji`] chain.
    #[cfg(feature = "db")]
    pub fn lookup_now(
        &mut self,
        line_idx: usize,
        char_idx: usize,
        db: &crate::data::db::DictionaryDatabase,
        deinflector: &Deinflector,
    ) -> Vec<Effect> {
        if self.is_blank_at(line_idx, char_idx) {
            return self.open_alternatives(line_idx, char_idx);
        }
        let Some(plan) = self.prepare_lookup(line_idx, char_idx) else {
            return Vec::new();
        };
        if plan.cached.is_some() {
            return Vec::new();
        }
        match crate::lookup::lookup_term_with_kanji(
            &plan.active_all_chars,
            plan.global_idx,
            &plan.window,
            db,
            deinflector,
        ) {
            Some(outcome) => self.apply_lookup(line_idx, char_idx, plan.token, outcome),
            None => self.lookup_failed(line_idx, char_idx, plan.token),
        }
    }

    // ---------------------------------------------------------------------
    // Bookmarks / copy
    // ---------------------------------------------------------------------

    /// Toggle the bookmark for the current lookup entry matching `term`
    /// without touching the DB: returns the candidate and new saved state,
    /// optimistically updates saved flags in the current snapshot and
    /// invalidates the lookup cache. The host persists via
    /// `data::bookmarks::toggle_bookmark` and may use `.into_effects()`.
    pub fn toggle_bookmark(&mut self, term_or_key: &str) -> Option<BookmarkToggle> {
        let snapshot = self.current_lookup.as_ref()?;
        let entry = snapshot.entries.iter().find(|entry| {
            entry.term == term_or_key
                || entry
                    .bookmark
                    .as_ref()
                    .is_some_and(|candidate| {
                        format!(
                            "{}｜{}｜{}",
                            candidate.kanji, candidate.reading, candidate.dictionary_name
                        ) == term_or_key
                    })
        })?;
        let candidate: BookmarkCandidate = entry.bookmark.clone()?;
        let saved = !entry.bookmark_saved;
        let key = candidate.key();
        if let Some(snapshot) = self.current_lookup.as_mut() {
            for entry in &mut snapshot.entries {
                if let Some(entry_bookmark) = &entry.bookmark {
                    if entry_bookmark.key() == key {
                        entry.bookmark_saved = saved;
                    }
                }
            }
        }
        self.lookup_cache.clear();
        Some(BookmarkToggle { candidate, saved })
    }

    /// Convenience: toggle bookmark and emit persistence + toast effects (or a
    /// "Cannot bookmark" toast when the term has no candidate).
    pub fn toggle_bookmark_effects(&mut self, term: &str) -> Vec<Effect> {
        match self.toggle_bookmark(term) {
            Some(toggle) => toggle.into_effects(),
            None => vec![Effect::Toast {
                text: format!("Cannot bookmark {term}"),
            }],
        }
    }

    fn copy_context(
        &self,
        line_idx: usize,
        char_idx: usize,
    ) -> Option<(String, usize, Vec<FormattedEntry>)> {
        let line = self.lines.get(line_idx)?;
        if char_idx >= line.text.chars().count() {
            return None;
        }
        // Copy targets belong to the lookup for this exact anchor; a
        // neighbour chip on another character has no lookup result (its menu
        // is just "Copy character").
        let lookup = self
            .current_lookup
            .as_ref()
            .filter(|lookup| lookup.line == line_idx && lookup.char_idx == char_idx)?;
        Some((
            lookup.window.clone(),
            lookup.max_len,
            lookup.entries.clone(),
        ))
    }

    /// Copy targets for a lookup anchor: highlight first, then the top entry's
    /// dictionary-form headword (deduplicated; see `overlay::copy_targets`).
    pub fn copy_targets(&self, line_idx: usize, char_idx: usize) -> Vec<CopyTarget> {
        let Some((window, max_len, entries)) = self.copy_context(line_idx, char_idx) else {
            return Vec::new();
        };
        copy_targets::targets(&window, max_len, &entries)
    }

    /// Long-press neighbour-chip menu: highlight, character, headword when the
    /// chip is the lookup anchor; a chip without a lookup result offers only
    /// its character.
    pub fn neighbour_copy_menu(&self, line_idx: usize, char_idx: usize) -> Vec<CopyTarget> {
        let Some(line) = self.lines.get(line_idx) else {
            return Vec::new();
        };
        let Some(character) = line.text.chars().nth(char_idx) else {
            return Vec::new();
        };
        let character = character.to_string();
        match self.copy_context(line_idx, char_idx) {
            Some((window, max_len, entries)) => {
                copy_targets::neighbour_menu(&window, max_len, &character, &entries)
            }
            None => copy_targets::neighbour_menu("", 0, &character, &[]),
        }
    }

    // ---------------------------------------------------------------------
    // Navigation (lazy nav graph + fallback)
    // ---------------------------------------------------------------------

    /// Rebuild the nav graph if dirty. Pages below [`MIN_NAV_BOXES`] or above
    /// [`MAX_NAV_BOXES`] boxes leave `nav_graph = None`, which enables the
    /// same-line left/right fallback in [`Self::navigate`].
    pub fn rebuild_nav_if_dirty(&mut self) -> bool {
        if !self.nav_dirty {
            return false;
        }
        self.build_nav_graph();
        true
    }

    /// Build the nav graph from all lines' character boxes under the page cap.
    pub fn build_nav_graph(&mut self) {
        self.nav_graph_builds = self.nav_graph_builds.wrapping_add(1);
        let mut boxes: Vec<BoundingBox> = Vec::new();
        let mut overflow = false;
        for line in &self.lines {
            if boxes.len() + line.char_boxes.len() > MAX_NAV_BOXES {
                boxes.clear();
                overflow = true;
                break;
            }
            boxes.extend(line.char_boxes.iter().cloned());
        }
        if overflow || boxes.len() < MIN_NAV_BOXES || boxes.len() > MAX_NAV_BOXES {
            self.nav_graph = None;
            self.nav_positions.clear();
        } else {
            let graph = NavGraph::build(&boxes);
            self.nav_positions = graph.positions.clone();
            self.nav_graph = Some(graph);
        }
        self.nav_dirty = false;
    }

    /// Mark the nav graph stale; next navigation rebuilds it.
    pub fn mark_nav_dirty(&mut self) {
        self.nav_graph = None;
        self.nav_positions.clear();
        self.nav_dirty = true;
    }

    /// Navigate the cursor with a gamepad action: graph-based when available,
    /// otherwise same-line left/right fallback (up/down decline). Returns true
    /// when the cursor moved.
    pub fn navigate(&mut self, action: GamepadAction) -> bool {
        let Some(dir) = navigate_direction(action) else {
            return false;
        };
        if self.lines.is_empty() {
            return false;
        }
        self.ensure_cursor_position();
        let Some(cursor) = self.cursor else {
            return false;
        };
        self.rebuild_nav_if_dirty();
        let global = self.get_global_idx(cursor.line, cursor.char_idx);
        if let Some(graph) = &self.nav_graph {
            let Some(target) = graph.navigate(global, dir) else {
                return false;
            };
            let Some((line_idx, char_idx)) = self.get_coords_from_global_idx(target) else {
                return false;
            };
            self.cursor = Some(Cursor::new(line_idx, char_idx));
            self.selection_len = 1;
            self.update_highlight_coords(line_idx, char_idx, 1);
            self.is_controller_navigation = true;
            return true;
        }
        // Same-line fallback (legacy path): only horizontal moves.
        match action {
            GamepadAction::NavigateLeft | GamepadAction::NavigateRight => {
                let delta = if action == GamepadAction::NavigateRight { 1 } else { -1 };
                let char_count = self.lines[cursor.line].text.chars().count();
                let next = cursor.char_idx as isize + delta;
                if next < 0 || next as usize >= char_count {
                    return false;
                }
                let char_idx = next as usize;
                self.cursor = Some(Cursor::new(cursor.line, char_idx));
                self.selection_len = 1;
                self.update_highlight_coords(cursor.line, char_idx, 1);
                self.is_controller_navigation = true;
                true
            }
            _ => false,
        }
    }

    // ---------------------------------------------------------------------
    // Geometry / gravity / refit / hit-testing
    // ---------------------------------------------------------------------

    /// Base image fit transform `(scale, offset_x, offset_y)` inside the
    /// window (the same fit the views draw with).
    pub fn image_fit(&self) -> (f32, f32, f32) {
        let img_w = self.img_w as f32;
        let img_h = self.img_h as f32;
        let base_scale = if img_w > 0.0 && img_h > 0.0 {
            (self.window_w / img_w).min(self.window_h / img_h)
        } else {
            1.0
        };
        let offset_x = (self.window_w - img_w * base_scale) / 2.0;
        let offset_y = (self.window_h - img_h * base_scale) / 2.0;
        (base_scale, offset_x, offset_y)
    }

    /// Image pixels -> window units using the base fit and the view's camera.
    pub fn screen_from_image(&self, x: f32, y: f32, camera: &CameraState) -> (f32, f32) {
        let (base_scale, offset_x, offset_y) = self.image_fit();
        let total_scale = base_scale * camera.scale;
        (
            x * total_scale + offset_x + camera.tx,
            y * total_scale + offset_y + camera.ty,
        )
    }

    /// Inverse of [`Self::screen_from_image`].
    pub fn image_from_screen(&self, x: f32, y: f32, camera: &CameraState) -> (f32, f32) {
        let (base_scale, offset_x, offset_y) = self.image_fit();
        let total_scale = base_scale * camera.scale;
        if total_scale.abs() < f32::EPSILON {
            return (x, y);
        }
        (
            (x - offset_x - camera.tx) / total_scale,
            (y - offset_y - camera.ty) / total_scale,
        )
    }

    /// Choose the panel side opposite the tapped character using the correct
    /// image-fit + camera transform. Landscape → End when the char is in the
    /// left half else Start; portrait → Bottom when in the top half else Top.
    pub fn update_gravity(&mut self, tapped_box: &BoundingBox, camera: &CameraState) -> Gravity {
        let center_x = tapped_box.x as f32 + tapped_box.w as f32 / 2.0;
        let center_y = tapped_box.y as f32 + tapped_box.h as f32 / 2.0;
        let (screen_x, screen_y) = self.screen_from_image(center_x, center_y, camera);
        if self.window_w > self.window_h {
            self.last_landscape_gravity = if screen_x < self.window_w / 2.0 {
                Gravity::End
            } else {
                Gravity::Start
            };
            self.last_landscape_gravity
        } else {
            self.last_portrait_gravity = if screen_y < self.window_h / 2.0 {
                Gravity::Bottom
            } else {
                Gravity::Top
            };
            self.last_portrait_gravity
        }
    }

    pub fn active_gravity(&self) -> Gravity {
        if self.window_w > self.window_h {
            self.last_landscape_gravity
        } else {
            self.last_portrait_gravity
        }
    }

    /// Status-bar clearance owed when the panel's top edge is the screen's top
    /// edge (not bottom-hung).
    pub fn dictionary_top_inset(&self, gravity: Gravity, status_bar_px: i32) -> i32 {
        if matches!(gravity, Gravity::Bottom) {
            0
        } else {
            status_bar_px
        }
    }

    /// Padded hit-test: returns the glyph whose padded box contains
    /// `(img_x, img_y)` (image pixels) with the nearest box centre. Padding
    /// follows mobile `glyph_rect`: `0.15 × box_h` clamped to 2..=8 points at
    /// `density` (points per pixel).
    pub fn nearest_glyph(
        &self,
        img_x: f32,
        img_y: f32,
        density: f32,
    ) -> Option<(usize, usize)> {
        let mut candidates = Vec::new();
        for (line_idx, line) in self.lines.iter().enumerate() {
            if line.text.is_empty() || line.char_boxes.is_empty() {
                continue;
            }
            let chars: Vec<char> = line.text.chars().collect();
            for (char_idx, b) in line.char_boxes.iter().enumerate() {
                if chars.get(char_idx).is_some() {
                    candidates.push((line_idx, char_idx, glyph_hit_rect_image(b, density)));
                }
            }
        }
        nearest_glyph(candidates, img_x, img_y)
    }

    /// Apply a container re-fit (`ImageShareFit::refit`) to line boxes, char
    /// boxes and quads, keeping the OCR text/alternatives/overrides and the
    /// lookup cache. Resets selection/panel/lookup anchor like mobile
    /// `refitBoxes` and marks derived data/nav dirty. A same-size identity
    /// transform is a complete no-op.
    pub fn refit(&mut self, refit: &Refit) -> Vec<Effect> {
        if refit.is_identity() {
            return Vec::new();
        }
        fn refit_box(b: &BoundingBox, refit: &Refit) -> BoundingBox {
            let left = refit.x(b.left());
            let top = refit.y(b.top());
            let right = refit.x(b.right());
            let bottom = refit.y(b.bottom());
            BoundingBox::new(
                left,
                top,
                (right - left).max(0),
                (bottom - top).max(0),
                b.confidence,
            )
        }
        self.line_boxes = self
            .line_boxes
            .iter()
            .map(|b| refit_box(b, refit))
            .collect();
        for line in &mut self.lines {
            line.char_boxes = line
                .char_boxes
                .iter()
                .map(|b| refit_box(b, refit))
                .collect();
            if let Some(quad) = &line.quad {
                line.quad = Some(refit_rotated_box(quad, refit));
            }
            for chunk in &mut line.chunk_boxes {
                let moved = refit_box(chunk, refit);
                *chunk = moved;
            }
        }
        self.cursor = None;
        self.selection_len = 0;
        self.highlights.clear();
        self.is_controller_navigation = false;
        self.panel = Panel::Closed;
        self.alternatives_anchor = None;
        self.manual_active = false;
        self.current_lookup = None;
        self.pending_lookup = None;
        self.lookup_state = LookupState::Idle;
        self.lookup_token = self.lookup_token.wrapping_add(1);
        self.refresh_global_data();
        Vec::new()
    }

    // ---------------------------------------------------------------------
    // View snapshot
    // ---------------------------------------------------------------------

    fn snapshot_anchor(&self) -> Option<Cursor> {
        if self.panel == Panel::Alternatives {
            self.alternatives_anchor.or(self.cursor)
        } else if let Some(pending) = &self.pending_lookup {
            Some(Cursor::new(pending.line, pending.char_idx))
        } else if let Some(current) = &self.current_lookup {
            Some(Cursor::new(current.line, current.char_idx))
        } else {
            self.cursor
        }
    }

    /// Build the serde-friendly view snapshot (camelCase field names). No
    /// flattened definition strings: entries are the shared node model.
    pub fn view_snapshot(&self) -> ViewSnapshot {
        let lines = self
            .lines
            .iter()
            .enumerate()
            .map(|(index, line)| {
                let chars: Vec<char> = line.text.chars().collect();
                let boxes: Vec<[f32; 4]> = line
                    .char_boxes
                    .iter()
                    .map(|b| [b.left() as f32, b.top() as f32, b.right() as f32, b.bottom() as f32])
                    .collect();
                let half_width: Vec<bool> =
                    chars.iter().map(|ch| is_half_width(*ch)).collect();
                SnapshotLine {
                    index,
                    text: line.text.clone(),
                    chars: chars.iter().map(|c| c.to_string()).collect(),
                    boxes,
                    char_boxes: line.char_boxes.clone(),
                    quad: line.quad,
                    tilt: line.tilt_deg(),
                    vertical: line.is_vertical,
                    screen_text: line.from_screen_text,
                    glyph_scale: line.glyph_scale,
                    char_scales: line.char_scales.clone().unwrap_or_default(),
                    half_width,
                }
            })
            .collect();

        let selection = self.cursor.map(|cursor| SelectionSnapshot {
            line: cursor.line,
            char_idx: cursor.char_idx,
            length: self.selection_len.max(1),
        });

        let lookup = if let Some(pending) = &self.pending_lookup {
            Some(SnapshotLookup {
                line: pending.line,
                char_idx: pending.char_idx,
                word: String::new(),
                max_len: 0,
                window: pending.window.clone(),
                entries: Vec::new(),
                loading: true,
                bookmarked: false,
                lookup_state: self.lookup_state.clone(),
            })
        } else {
            self.current_lookup.as_ref().map(|current| SnapshotLookup {
                line: current.line,
                char_idx: current.char_idx,
                word: current.word.clone(),
                max_len: current.max_len,
                window: current.window.clone(),
                entries: current.entries.clone(),
                loading: false,
                bookmarked: current.entries.iter().any(|entry| entry.bookmark_saved),
                lookup_state: self.lookup_state.clone(),
            })
        };

        let alternatives = if self.panel == Panel::Alternatives {
            let anchor = self.alternatives_anchor.or(self.cursor);
            anchor.and_then(|anchor| {
                self.alternatives_ui_state(Some(anchor.line), Some(anchor.char_idx))
                    .map(|ui| SnapshotAlternatives {
                        line: anchor.line,
                        char_idx: anchor.char_idx,
                        manual: true,
                        manual_active: self.manual_active,
                        candidates: ui
                            .candidates
                            .into_iter()
                            .map(|candidate| SnapshotCandidate {
                                ch: candidate.char.to_string(),
                                selected: candidate.is_selected,
                                source: source_name(candidate.source).to_string(),
                            })
                            .collect(),
                    })
            })
        } else {
            None
        };

        let neighbors = self.snapshot_anchor().and_then(|anchor| {
            let lines = self.neighbor_ui_state();
            let nonempty: Vec<&NeighborLine> =
                lines.iter().filter(|line| !line.chars.is_empty()).collect();
            if nonempty.is_empty() {
                return None;
            }
            // Keep document order: the strip/column highlights the selected
            // line in place instead of rotating the list whenever the anchor
            // moves (which made earlier lines jump to the far end and vanish
            // from the visible strip when tapping a neighbour).
            let ordered: Vec<SnapshotNeighborLine> = nonempty
                .iter()
                .map(|line| SnapshotNeighborLine {
                    line: line.line_idx,
                    chars: line.chars.iter().map(|c| c.text.clone()).collect(),
                })
                .collect();
            Some(SnapshotNeighbors {
                lines: ordered,
                selected_line: anchor.line,
                selected_char: anchor.char_idx,
            })
        });

        ViewSnapshot {
            generation: self.generation,
            status: self.status.clone(),
            progress: self.progress,
            loading: self.loading || self.lookup_state.is_loading(),
            density: self.density,
            status_bar_height: self.status_bar_height,
            image_width: self.img_w,
            image_height: self.img_h,
            window_width: self.window_w,
            window_height: self.window_h,
            lines,
            line_boxes: self.line_boxes.clone(),
            selection,
            highlights: self.highlights.clone(),
            lookup,
            alternatives,
            neighbors,
            panel: (self.panel != Panel::Closed).then_some(self.panel),
            manual_active: self.manual_active,
            toast: self.toast.clone(),
            show_back: self.show_back,
            show_diff: self.show_diff,
            face: self.face,
            show_pitch: self.show_pitch,
            overlay_screenshot_alpha: self.overlay_screenshot_alpha,
        }
    }

    /// Serialise [`Self::view_snapshot`] to camelCase JSON.
    pub fn view_snapshot_json(&self) -> String {
        snapshot_json(&self.view_snapshot())
    }
}

fn source_name(source: Source) -> &'static str {
    match source {
        Source::Head => "head",
        Source::Components => "components",
        Source::Variant => "variant",
        Source::Lm => "lm",
    }
}

// ---------------------------------------------------------------------------
// Effect helpers for copy targets
// ---------------------------------------------------------------------------

/// The clipboard effect for one copy target (label is the clip description).
pub fn copy_target_effect(target: &CopyTarget) -> Effect {
    Effect::Clipboard {
        value: target.value.clone(),
        label: target.clip_label.clone(),
    }
}

/// Clipboard + in-overlay confirmation toast for one target.
pub fn copy_target_effects(target: &CopyTarget) -> Vec<Effect> {
    vec![
        copy_target_effect(target),
        Effect::Toast {
            text: copy_targets::copied_confirmation(&target.value),
        },
    ]
}

#[cfg(test)]
mod tests;
