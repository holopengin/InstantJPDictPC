//! OCR viewer, rendered with the shared `jpdict-ui` overlay surface.
//!
//! The shared [`OverlaySession`] owns the overlay state machine (lines,
//! selection, lookup cache, panels, alternatives, navigation, copy targets,
//! bookmarks); this file is the desktop host glue: window/image loading, the
//! OCR worker channel, host-owned camera/zoom/pointer geometry, clipboard and
//! bookmark persistence, and keyboard mapping. Rendering goes through
//! `jpdict_ui::overlay_view` with the shared side-column desktop seam.

use std::cell::{Cell as StdCell, RefCell};
use std::collections::HashSet;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::anyhow;
use rune::{
    col, el, row, text, AppSpec, Color, Cx, El, Key, KeyEvent, Pixels, ScrollSpec, TextEdit, Tx,
    Transition, WheelEvent,
};

use jpdict_core::app_settings::AppSettings;
use jpdict_core::data::bookmarks;
use jpdict_core::data::db::DictionaryDatabase;
use jpdict_core::lookup::{lookup_term_with_kanji, search_definitions};
use jpdict_core::models::*;
use jpdict_core::overlay::copy_targets::{self, CopyTarget};
use jpdict_core::overlay_font::FontFace;
use jpdict_core::overlay_session::{
    CameraState, Effect as SessionEffect, OverlaySession, Panel, SnapshotLine,
};
use jpdict_core::util::deinflector::Deinflector;
use jpdict_ui::action::{ActionQueue, ActionSink, OverlayAction};
use jpdict_ui::alternatives::{
    AlternativesModel, AlternativesPreview, CandidateModel, ManualInput,
};
use jpdict_ui::entry::{self, EntryOptions};
use jpdict_ui::glyph::{
    CameraState as UiCameraState, DragTracker, GlyphFitMode, GlyphLine, GlyphQuad, GlyphSelection,
    ZoomMode,
};
use jpdict_ui::lookup::LookupPanelModel;
use jpdict_ui::neighbors::{NeighborLineModel, NeighborsModel};
use jpdict_ui::overlay::{
    self as overlay_ui, OverlayLayout, OverlayModel, OverlayResources, PanelKind,
};
use jpdict_ui::theme::{self, InputKind, SheetStyle};
use jpdict_ui::widgets;

/// Messages the background bootstrap thread sends to the viewer.
pub enum BootstrapMsg {
    /// RGBA pixels (width × height × 4) and dimensions.
    ImageReady(Vec<u8>, u32, u32),
    DictReady(Arc<DictionaryDatabase>),
    DeinflectReady(Arc<Deinflector>),
    /// Complete initial result set: `annotations[i]` is detection box `i`,
    /// detection-only (`line: None`) where recognition produced no text.
    Results(Vec<DetectedAnnotation>),
    /// Complete replacement detection+recognition result after a live retune.
    Retuned(Vec<DetectedAnnotation>),
}

/// A live retune request sent from the viewer to the OCR worker.
#[derive(Clone, Copy)]
pub struct TuneCmd {
    pub thresh: f32,
    pub unclip: f32,
}

/// Commands sent from the viewer to the worker that owns the OCR engine and
/// the current image.
pub enum WorkerCmd {
    Tune(TuneCmd),
    Reload(PathBuf),
}

/// Mobile `BlankGaps.apply`: materialise every measured gap as a placeholder.
fn apply_blank_gaps(line: &LineResult) -> LineResult {
    jpdict_core::blank_gaps::apply_blank_gaps(line)
}

fn glyph_line_from_snapshot(line: &SnapshotLine) -> GlyphLine {
    GlyphLine {
        index: line.index,
        text: line.text.clone(),
        chars: line.chars.clone(),
        boxes: line.boxes.clone(),
        tilt: line.tilt,
        vertical: line.vertical,
        screen_text: line.screen_text,
        glyph_scale: line.glyph_scale,
        char_scales: line.char_scales.clone(),
        half_width: line.half_width.clone(),
        quad: line.quad.as_ref().map(GlyphQuad::from),
    }
}

fn panel_on_right(session: &OverlaySession) -> bool {
    matches!(session.active_gravity(), Gravity::End)
}

fn copy_target_effects(target: &CopyTarget) -> Vec<SessionEffect> {
    jpdict_core::overlay_session::copy_target_effects(target)
}

fn bookmark_matches(entry: &FormattedEntry, term_or_key: &str) -> bool {
    entry.term == term_or_key
        || entry.bookmark.as_ref().is_some_and(|b| {
            b.kanji == term_or_key
                || format!("{}｜{}｜{}", b.kanji, b.reading, b.dictionary_name) == term_or_key
        })
}

// ---------------------------------------------------------------------------
// OcrViewer
// ---------------------------------------------------------------------------

pub struct OcrViewer {
    /// Live screenshot pixels; `.pixels()` draws them into the world.
    image_pixels: Option<Pixels>,
    /// Original RGBA bytes for the blue/red OCR diff view.
    source_rgba: Option<(u32, u32, Vec<u8>)>,
    /// Decoded image, cached for character preview crops.
    decoded_image: RefCell<Option<image::DynamicImage>>,
    pub img_w: u32,
    pub img_h: u32,
    /// Window dimensions in points.
    pub window_width: f32,
    pub window_height: f32,
    pub annotations: Rc<Vec<DetectedAnnotation>>,
    pub annotations_sync_dirty: StdCell<bool>,
    /// Lines whose text has been user-edited (via alternative/manual selection).
    pub edited_lines: HashSet<usize>,
    /// Shared overlay session state machine.
    pub session: OverlaySession,
    /// Host-owned camera (zoom + pan in logical overlay points). The shared
    /// session takes this by reference for gravity/hit math.
    pub camera: CameraState,
    pub db: Option<Arc<DictionaryDatabase>>,
    pub deinflector: Option<Arc<Deinflector>>,
    pub is_zooming: bool,
    pub zoom_idle_frames: u32,
    /// Cached character preview image for the alternatives panel.
    cached_preview: RefCell<Option<(usize, usize, Pixels)>>,
    /// Lazy blue-scan image for the OCR diff view.
    diff_image: RefCell<Option<Pixels>>,
    pub det_thresh: f32,
    pub det_unclip: f32,
    pub det_thresh_default: f32,
    pub det_unclip_default: f32,
    pub det_box_count: usize,
    pub det_busy: bool,
    pub det_hud_visible: bool,
    /// #43/#86: whether the dictionary panel draws the pitch-accent line.
    pub show_pitch: bool,
    /// Whether blank-gap placeholders are materialised on OCR results.
    pub blank_gaps: bool,
    /// Whether the overlay shows the diff-view button (AppSettings).
    pub show_diff_button: bool,
    /// Whether the diff view is currently active.
    pub diff_active: bool,
    toast_until: Option<Instant>,
    /// Screenshot opacity under the overlay scrim.
    overlay_screenshot_alpha: f32,
    /// Persistent pan state across Rune view rebuilds.
    drag_tracker: DragTracker,
}

impl OcrViewer {
    pub fn new_empty(window_w: f32, window_h: f32, face: FontFace) -> Self {
        let ui_scale = (window_w / 1280.0).clamp(0.5, 4.0);
        let mut session = OverlaySession::new(1, 1, window_w / ui_scale, window_h / ui_scale);
        session.face = face;
        Self {
            image_pixels: None,
            source_rgba: None,
            decoded_image: RefCell::new(None),
            img_w: 1,
            img_h: 1,
            window_width: window_w,
            window_height: window_h,
            annotations: Rc::new(Vec::new()),
            annotations_sync_dirty: StdCell::new(false),
            edited_lines: HashSet::new(),
            session,
            camera: CameraState::default(),
            db: None,
            deinflector: None,
            is_zooming: false,
            zoom_idle_frames: 0,
            cached_preview: RefCell::new(None),
            diff_image: RefCell::new(None),
            det_thresh: jpdict_core::ocr_engine::default_det_thresh(),
            det_unclip: jpdict_core::ocr_engine::default_det_unclip(),
            det_thresh_default: jpdict_core::ocr_engine::default_det_thresh(),
            det_unclip_default: jpdict_core::ocr_engine::default_det_unclip(),
            det_box_count: 0,
            det_busy: false,
            det_hud_visible: false,
            show_pitch: false,
            blank_gaps: true,
            show_diff_button: false,
            diff_active: false,
            toast_until: None,
            overlay_screenshot_alpha: 0.86,
            drag_tracker: DragTracker::new(),
        }
    }

    /// Apply persisted settings that affect rendering/gestures.
    pub fn apply_settings(&mut self, settings: &AppSettings) {
        self.show_pitch = settings.pitch_accent;
        self.session.show_pitch = settings.pitch_accent;
        self.session.face = settings.overlay_font;
        self.blank_gaps = settings.blank_gaps;
        self.show_diff_button = settings.show_overlay_diff_button;
        self.session.show_diff = settings.show_overlay_diff_button;
        self.session.set_overlay_screenshot_alpha(settings.overlay_screenshot_alpha);
        self.overlay_screenshot_alpha = settings.overlay_screenshot_alpha;
    }

    /// Set the screenshot after the bootstrap thread decoded it.
    pub fn set_image(&mut self, rgba_pixels: Vec<u8>, w: u32, h: u32) {
        let pixels = Pixels::new();
        pixels.set(w, h, rgba_pixels.clone());
        self.image_pixels = Some(pixels);
        self.source_rgba = Some((w, h, rgba_pixels.clone()));
        self.img_w = w;
        self.img_h = h;
        self.session.set_image_size(w, h);
        *self.decoded_image.borrow_mut() =
            image::RgbaImage::from_raw(w, h, rgba_pixels).map(image::DynamicImage::ImageRgba8);
    }

    /// Clear the current image state before a dropped image is processed.
    pub fn prepare_for_reload(&mut self) {
        self.image_pixels = None;
        self.source_rgba = None;
        *self.decoded_image.borrow_mut() = None;
        self.cached_preview.borrow_mut().take();
        self.diff_image.borrow_mut().take();
        self.annotations = Rc::new(Vec::new());
        self.annotations_sync_dirty.set(true);
        self.edited_lines.clear();
        self.session.set_lines(Vec::new(), Vec::new());
        self.session.status.clear();
        self.session.toast = None;
        self.camera = CameraState::default();
        self.diff_active = false;
        self.toast_until = None;
    }

    /// Crop the screenshot to show the given character with padding.
    pub fn crop_character_image(&self, line_idx: usize, char_idx: usize) -> Option<Pixels> {
        let line = self.session.lines.get(line_idx)?;
        let box_item = line.char_boxes.get(char_idx)?;
        let img = self.decoded_image.borrow();
        let img = img.as_ref()?;
        let (img_w, img_h) = (img.width() as i32, img.height() as i32);

        let pad = (box_item.h as f32 * 0.2) as i32;
        let crop_left = (box_item.left() - pad).max(0);
        let crop_top = (box_item.top() - pad).max(0);
        let crop_right = (box_item.right() + pad).min(img_w);
        let crop_bottom = (box_item.bottom() + pad).min(img_h);
        let crop_w = (crop_right - crop_left).max(1) as u32;
        let crop_h = (crop_bottom - crop_top).max(1) as u32;

        let cropped = img
            .crop_imm(crop_left as u32, crop_top as u32, crop_w, crop_h)
            .to_rgba8();
        let pixels = Pixels::new();
        pixels.set(crop_w, crop_h, cropped.into_raw());
        Some(pixels)
    }

    fn refresh_gravity(&mut self, line_idx: usize, char_idx: usize) {
        if let Some(b) = self
            .session
            .lines
            .get(line_idx)
            .and_then(|line| line.char_boxes.get(char_idx))
            .cloned()
        {
            let camera = self.camera;
            self.session.update_gravity(&b, &camera);
        }
    }

    pub fn show_toast(&mut self, text: impl Into<String>) {
        self.session.toast = Some(text.into());
        self.toast_until = Some(Instant::now() + Duration::from_millis(1800));
    }

    fn expire_toast(&mut self) -> bool {
        if let Some(until) = self.toast_until {
            if Instant::now() >= until {
                self.session.toast = None;
                self.toast_until = None;
                return true;
            }
        }
        false
    }

    /// Apply session effects on the host: DB lookups run synchronously here,
    /// previews crop the decoded image, clipboard/bookmark writes happen via
    /// the platform seams. Returns `true` when the overlay should close.
    pub fn apply_effects(&mut self, effects: Vec<SessionEffect>) -> bool {
        let mut close_overlay = false;
        for effect in effects {
            match effect {
                SessionEffect::CloseOverlay => close_overlay = true,
                SessionEffect::RequestLookup {
                    line,
                    char_idx,
                    token,
                    window,
                    global_idx,
                } => {
                    let outcome = match (self.db.as_ref(), self.deinflector.as_ref()) {
                        (Some(db), Some(deinf)) => lookup_term_with_kanji(
                            &self.session.active_all_chars,
                            global_idx,
                            &window,
                            db,
                            deinf,
                        ),
                        _ => None,
                    };
                    let next = match outcome {
                        Some(outcome) => {
                            self.session.apply_lookup(line, char_idx, token, outcome)
                        }
                        None => self.session.lookup_failed(line, char_idx, token),
                    };
                    if self.apply_effects(next) {
                        close_overlay = true;
                    }
                }
                SessionEffect::RequestPreview { line, char_idx } => {
                    if let Some(px) = self.crop_character_image(line, char_idx) {
                        *self.cached_preview.borrow_mut() =
                            Some((line, char_idx, px));
                    }
                }
                SessionEffect::Clipboard { value, label } => {
                    let _ = label;
                    if let Err(e) = crate::settings_window::copy_to_clipboard(&value) {
                        self.show_toast(format!("Could not copy: {e}"));
                    }
                }
                SessionEffect::Toast { text } => self.show_toast(text),
                SessionEffect::PersistBookmark { candidate, saved } => {
                    if let Some(db) = self.db.as_ref() {
                        let current = bookmarks::is_bookmarked(db, &candidate.key())
                            .unwrap_or(false);
                        if current != saved {
                            let _ = bookmarks::toggle_bookmark(db, &candidate);
                        }
                        self.session.invalidate_lookup_cache();
                    }
                }
            }
        }
        close_overlay
    }

    fn write_sample_sidecar(&self, line_idx: usize) {
        let Some(line) = self.session.lines.get(line_idx) else {
            return;
        };
        let Some(txt) = line.sample_txt.as_ref() else {
            return;
        };
        if let Err(e) = std::fs::write(txt, &line.text) {
            eprintln!("[dataset] failed to update {}: {e}", txt.display());
        } else {
            eprintln!("[dataset] updated {}", txt.display());
        }
    }

    /// Tap/select a glyph and run the shared lookup chain (blank → alternatives).
    pub fn tap_glyph(&mut self, line_idx: usize, char_idx: usize) {
        self.refresh_gravity(line_idx, char_idx);
        let effects = self.session.tap_glyph(line_idx, char_idx);
        self.apply_effects(effects);
    }

    /// Open the alternatives panel for a glyph.
    pub fn open_alternatives(&mut self, line_idx: usize, char_idx: usize) {
        self.refresh_gravity(line_idx, char_idx);
        let effects = self.session.open_alternatives(line_idx, char_idx);
        self.apply_effects(effects);
    }

    /// Close one layer with Escape/back semantics. Returns true when the
    /// overlay itself should close.
    pub fn close_layer(&mut self) -> bool {
        let effects = self.session.close_layer();
        self.apply_effects(effects)
    }

    /// Select one of the alternatives for the current character.
    pub fn select_alternative(&mut self, ch: char) {
        let anchor = self
            .session
            .alternatives_anchor
            .or(self.session.cursor)
            .map(|c| (c.line, c.char_idx));
        let effects = self.session.select_alternative(ch);
        self.apply_effects(effects);
        if let Some((line_idx, _)) = anchor {
            self.edited_lines.insert(line_idx);
            self.annotations_sync_dirty.set(true);
            self.write_sample_sidecar(line_idx);
        }
    }

    /// Apply a manual character correction at a glyph anchor.
    pub fn manual_correction(&mut self, line_idx: usize, char_idx: usize, ch: char) {
        let effects = self.session.update_character(line_idx, char_idx, ch);
        self.apply_effects(effects);
        self.edited_lines.insert(line_idx);
        self.annotations_sync_dirty.set(true);
        self.write_sample_sidecar(line_idx);
        self.refresh_gravity(line_idx, char_idx);
    }

    /// Resolve a bookmark toggle action key (entry term or `kanji｜reading｜dict`
    /// candidate key) and toggle through the shared session/effects.
    pub fn toggle_bookmark_action(&mut self, term_or_key: &str) {
        let term = self
            .session
            .current_lookup
            .as_ref()
            .and_then(|lookup| {
                lookup
                    .entries
                    .iter()
                    .find(|entry| bookmark_matches(entry, term_or_key))
                    .map(|entry| entry.term.clone())
            })
            .unwrap_or_else(|| term_or_key.to_string());
        let effects = self.session.toggle_bookmark_effects(&term);
        self.apply_effects(effects);
    }

    pub fn copy_targets_at(&self, line_idx: usize, char_idx: usize) -> Vec<CopyTarget> {
        self.session.copy_targets(line_idx, char_idx)
    }

    pub fn neighbour_copy_menu(&self, line_idx: usize, char_idx: usize) -> Vec<CopyTarget> {
        self.session.neighbour_copy_menu(line_idx, char_idx)
    }

    pub fn copy_target(&mut self, target: &CopyTarget) {
        let effects = copy_target_effects(target);
        self.apply_effects(effects);
    }

    pub fn toggle_diff(&mut self) {
        if !self.show_diff_button {
            return;
        }
        self.diff_active = !self.diff_active;
        if self.diff_active && self.diff_image.borrow().is_none() {
            if let Some((w, h, rgba)) = self.source_rgba.as_ref() {
                let pixels = jpdict_ui::glyph::diff_pixels(*w, *h, rgba);
                *self.diff_image.borrow_mut() = Some(pixels);
            }
        }
    }

    /// Navigate the alternatives selection when the alt panel is open.
    pub fn navigate_alternatives(&mut self, dir: GamepadAction) {
        let anchor = self
            .session
            .alternatives_anchor
            .or(self.session.cursor)
            .map(|c| (c.line, c.char_idx));
        let is_landscape = self.window_width > self.window_height;
        let effects = self
            .session
            .navigate_alternatives_apply(dir, is_landscape);
        self.apply_effects(effects);
        if let Some((line_idx, _)) = anchor {
            self.edited_lines.insert(line_idx);
            self.annotations_sync_dirty.set(true);
            self.write_sample_sidecar(line_idx);
        }
    }

    /// Logical viewport scale from the 1280-pt desktop grid.
    pub fn ui_scale(&self) -> f32 {
        (self.window_width / 1280.0).clamp(0.5, 4.0)
    }

    fn logical_width(&self) -> f32 {
        self.window_width / self.ui_scale()
    }

    fn logical_height(&self) -> f32 {
        self.window_height / self.ui_scale()
    }

    pub fn apply_ocr_batch(&mut self, annotations: Vec<DetectedAnnotation>) {
        let mut lines: Vec<LineResult> = Vec::new();
        let mut anns: Vec<DetectedAnnotation> = Vec::with_capacity(annotations.len());
        for annotation in annotations {
            let mut annotation = annotation;
            if self.blank_gaps {
                if let Some(line) = annotation.line.take() {
                    annotation.line = Some(apply_blank_gaps(&line));
                }
            }
            if let Some(line) = annotation.line.clone() {
                lines.push(line);
            }
            anns.push(annotation);
        }
        self.annotations = Rc::new(anns);
        self.det_box_count = self.annotations.len();
        let line_boxes: Vec<BoundingBox> = lines
            .iter()
            .flat_map(|line| line.chunk_boxes.iter().cloned())
            .collect();
        let total_chars: usize = lines.iter().map(|l| l.text.chars().count()).sum();
        self.session.set_lines(lines, line_boxes);
        self.session.status = if self.session.lines.is_empty() {
            "No text found".to_string()
        } else {
            format!("{} ln | {} chr", self.session.lines.len(), total_chars)
        };
        self.session.ensure_cursor_position();
        self.annotations_sync_dirty.set(true);
    }

    pub fn adjust_det_tuning(&mut self, param: DetParam, delta: f32) {
        match param {
            DetParam::Threshold => self.det_thresh = (self.det_thresh + delta).clamp(0.01, 0.99),
            DetParam::Unclip => self.det_unclip = (self.det_unclip + delta).clamp(0.0, 5.0),
        }
    }

    pub fn reset_det_tuning(&mut self) {
        self.det_thresh = self.det_thresh_default;
        self.det_unclip = self.det_unclip_default;
    }

    pub fn toggle_det_hud(&mut self) {
        self.det_hud_visible = !self.det_hud_visible;
    }

    pub fn apply_retune(&mut self, annotations: Vec<DetectedAnnotation>) {
        self.edited_lines.clear();
        self.session.set_lines(Vec::new(), Vec::new());
        self.apply_ocr_batch(annotations);
        self.annotations_sync_dirty.set(true);
    }

    fn det_hud_text(&self) -> String {
        format!(
            "DET {:.2}  UNCLIP {:.2}  boxes {}{}   [/] unclip  -/= thresh  R reset  F1 hide",
            self.det_thresh,
            self.det_unclip,
            self.det_box_count,
            if self.det_busy {
                "  (re-running…)"
            } else {
                ""
            },
        )
    }

    /// Nudge the camera so `(line_idx, char_idx)` stays visible when zoomed.
    pub fn ensure_cursor_visible(&mut self, line_idx: usize, char_idx: usize) {
        let Some(char_box) = self
            .session
            .lines
            .get(line_idx)
            .and_then(|line| line.char_boxes.get(char_idx))
            .cloned()
        else {
            return;
        };
        let camera = self.camera;
        self.refresh_gravity(line_idx, char_idx);
        if self.camera.scale > 1.01 {
            let (sx, sy) = self.session.screen_from_image(
                char_box.x as f32,
                char_box.y as f32,
                &camera,
            );
            let (ex, ey) = self.session.screen_from_image(
                (char_box.x + char_box.w) as f32,
                (char_box.y + char_box.h) as f32,
                &camera,
            );
            let sw = (ex - sx).max(1.0);
            let sh = (ey - sy).max(1.0);
            let logical_w = self.logical_width();
            let logical_h = self.logical_height();
            let margin = 30.0;
            let panel_margin = 10.0;
            let panel_w = 300.0;
            let (vis_left, vis_right) = if self.session.panel != Panel::Closed {
                if panel_on_right(&self.session) {
                    (margin, logical_w - panel_w - panel_margin)
                } else {
                    (panel_w + panel_margin, logical_w - margin)
                }
            } else {
                (margin, logical_w - margin)
            };
            if sx + sw > vis_right {
                self.camera.tx -= (sx + sw) - vis_right;
            }
            if sx < vis_left {
                self.camera.tx += vis_left - sx;
            }
            if sy + sh > logical_h - margin {
                self.camera.ty -= (sy + sh) - (logical_h - margin);
            }
            if sy < margin {
                self.camera.ty += margin - sy;
            }
        }
    }

    /// Zoom the host camera by `factor` anchored at local point `(x, y)`.
    pub fn zoom_by(&mut self, factor: f32, x: f32, y: f32) {
        let old = self.camera.scale.max(0.01);
        let new = (old * factor).clamp(0.5, 5.0);
        let actual = new / old;
        let (_, origin_x, origin_y) = self.session.image_fit();
        let dx = x - origin_x;
        let dy = y - origin_y;
        self.camera.scale = new;
        self.camera.tx = dx - (dx - self.camera.tx) * actual;
        self.camera.ty = dy - (dy - self.camera.ty) * actual;
        self.is_zooming = true;
        self.zoom_idle_frames = 0;
    }

    // ── shared overlay model ─────────────────────────────────────────────

    pub fn build_overlay_model(&self) -> OverlayModel {
        let snapshot = self.session.view_snapshot();
        let lines: Vec<GlyphLine> = snapshot
            .lines
            .iter()
            .map(glyph_line_from_snapshot)
            .collect();
        let selection = snapshot
            .selection
            .as_ref()
            .map(|s| GlyphSelection::new(s.line, s.char_idx, s.length));
        let lookup = snapshot.lookup.as_ref().map(|l| {
            let mut panel = LookupPanelModel::from_formatted(
                l.line,
                l.char_idx,
                l.word.clone(),
                l.loading,
                &l.entries,
            );
            panel.show_pitch = self.session.show_pitch;
            panel.show_bookmark = true;
            panel
        });
        let alternatives = snapshot.alternatives.as_ref().map(|a| AlternativesModel {
            line: a.line,
            char: a.char_idx,
            manual: a.manual,
            allow_manual: true,
            candidates: a
                .candidates
                .iter()
                .map(|c| CandidateModel {
                    ch: c.ch.clone(),
                    selected: c.selected,
                    source: c.source.clone(),
                })
                .collect(),
            fallback_glyph: None,
            preview: None,
        });
        let neighbors = snapshot.neighbors.as_ref().map(|n| NeighborsModel {
            lines: n
                .lines
                .iter()
                .map(|line| NeighborLineModel {
                    line: line.line,
                    chars: line.chars.clone(),
                })
                .collect(),
            selected_line: n.selected_line,
            selected_char: n.selected_char,
        });
        let panel = match snapshot.panel {
            Some(Panel::Lookup) => Some(PanelKind::Lookup),
            Some(Panel::Alternatives) => Some(PanelKind::Alternatives),
            _ => None,
        };
        OverlayModel {
            generation: snapshot.generation,
            status: snapshot.status.clone(),
            progress: snapshot.progress.unwrap_or(-1.0),
            loading: snapshot.loading,
            density: self.ui_scale(),
            status_bar_height: 0.0,
            image_width: snapshot.image_width.max(1),
            image_height: snapshot.image_height.max(1),
            lines,
            selection,
            lookup,
            alternatives,
            neighbors,
            toast: self.session.toast.clone(),
            panel,
            show_back: false,
            show_diff: self.show_diff_button,
            diff: self.diff_active,
            overlay_screenshot_alpha: self.overlay_screenshot_alpha,
            ..OverlayModel::default()
        }
    }

    pub fn build_overlay_layout(&self) -> OverlayLayout {
        let ui_scale = self.ui_scale();
        let (base_scale, origin_x, origin_y) = self.session.image_fit();
        let layer_camera = UiCameraState {
            // The root is scaled by `ui_scale`; image points are already
            // px / density, so the layer's camera scale carries density back.
            scale: base_scale * ui_scale * self.camera.scale.max(0.01),
            tx: origin_x + self.camera.tx,
            ty: origin_y + self.camera.ty,
        };
        OverlayLayout {
            safe_area: [0.0; 4],
            keyboard_inset: 0.0,
            viewport: (self.logical_width(), self.logical_height()),
            camera: layer_camera,
            zoom_mode: ZoomMode::Relayout,
            sheet_style: SheetStyle::SideColumn {
                right: panel_on_right(&self.session),
            },
            input: InputKind::Pointer,
            panel_height: None,
            panel_at_top: None,
            tap_y: None,
            ui_scale: 1.0,
            allow_manual: true,
            show_bookmark: true,
            long_press_copy: true,
            show_boxes: None,
            fit_mode: GlyphFitMode::Mobile,
            screenshot_alpha: Some(self.overlay_screenshot_alpha),
            side_column_width: theme::sheet::SIDE_COLUMN_WIDTH,
            drag_tracker: self.drag_tracker.clone(),
        }
    }

    pub fn build_overlay_resources(&self) -> OverlayResources {
        let preview = self
            .cached_preview
            .borrow()
            .as_ref()
            .map(|(line, char_idx, pixels)| AlternativesPreview {
                line: *line,
                char: *char_idx,
                pixels: pixels.clone(),
            });
        let diff_image = if self.diff_active {
            self.diff_image.borrow().clone()
        } else {
            None
        };
        OverlayResources {
            image: self.image_pixels.clone(),
            diff_image,
            preview,
        }
    }

    /// Build the shared overlay surface for a frame. The host passes its own
    /// manual `TextEdit` binding so the shared alternatives panel's inline
    /// correction row edits host state.
    pub fn view(&self, s: &ViewerApp, actions: &ActionSink<OverlayAction>) -> El {
        let model = self.build_overlay_model();
        let layout = self.build_overlay_layout();
        let resources = self.build_overlay_resources();
        let theme = theme::overlay_theme();
        let manual = if self.session.panel == Panel::Alternatives {
            let field = rune::text_input(&s.manual_edit, theme::typography::BODY)
                .key("manual")
                .single_line()
                .label("Correct character")
                .placeholder("Type the character", theme.text_secondary)
                .color(theme.text)
                .on_edit(|s: &mut ViewerApp| &mut s.manual_edit)
                .on_input_change(|s: &mut ViewerApp, _tx: &mut Tx| {
                    *s.manual_text.borrow_mut() = s.manual_edit.text.clone();
                });
            let field = widgets::field_chrome(field, &theme);
            let shared = s.manual_text.clone();
            Some(ManualInput::new(field, move || shared.borrow().clone()))
        } else {
            None
        };
        overlay_ui::overlay_view(&model, &layout, &resources, manual, &theme, actions)
    }
}

// ---------------------------------------------------------------------------
// ViewerApp — the Rune application state around OcrViewer
// ---------------------------------------------------------------------------

pub struct ViewerApp {
    pub viewer: OcrViewer,
    rx: Receiver<BootstrapMsg>,
    worker_tx: Mutex<Sender<WorkerCmd>>,
    held: Option<(GamepadAction, Instant)>,
    repeat_count: u64,
    repeat_delay_ms: u64,
    repeat_interval_ms: u64,
    /// Shared overlay UI actions collected from Rune callbacks.
    actions: ActionQueue<OverlayAction>,
    /// Host-owned manual correction field shared with the alternatives panel.
    manual_edit: TextEdit,
    manual_text: Rc<RefCell<String>>,
    /// Long-press/right-click copy target menu.
    copy_menu: Option<Vec<CopyTarget>>,
    /// Desktop manual lookup / EN→JP gloss search overlay.
    search_open: bool,
    search_en_to_jp: bool,
    search_edit: TextEdit,
    search_results: Vec<FormattedEntry>,
    search_status: String,
    /// Last keyboard-scrolled offset for the shared dictionary panel.
    dict_scroll: f32,
}

impl ViewerApp {
    #[cfg(test)]
    pub fn new(viewer: OcrViewer, rx: Receiver<BootstrapMsg>, worker_tx: Sender<WorkerCmd>) -> Self {
        Self::new_with_settings(viewer, rx, worker_tx, &AppSettings::default())
    }

    pub fn new_with_settings(
        viewer: OcrViewer,
        rx: Receiver<BootstrapMsg>,
        worker_tx: Sender<WorkerCmd>,
        settings: &AppSettings,
    ) -> Self {
        Self {
            viewer,
            rx,
            worker_tx: Mutex::new(worker_tx),
            held: None,
            repeat_count: 0,
            repeat_delay_ms: settings.gamepad.delay_ms.clamp(100, 1000) as u64,
            repeat_interval_ms: settings.gamepad.repeat_interval_ms(),
            actions: ActionQueue::new(),
            manual_edit: TextEdit::new(""),
            manual_text: Rc::new(RefCell::new(String::new())),
            copy_menu: None,
            search_open: false,
            search_en_to_jp: settings.manual_lookup_mode == "en_to_jp",
            search_edit: TextEdit::new(""),
            search_results: Vec::new(),
            search_status: String::new(),
            dict_scroll: 0.0,
        }
    }

    /// Drop a new image into this window: clear the current result and ask
    /// the OCR worker to process the image at the existing window size.
    pub fn reload_image(&mut self, path: PathBuf) {
        self.viewer.prepare_for_reload();
        if let Ok(tx) = self.worker_tx.lock() {
            let _ = tx.send(WorkerCmd::Reload(path));
        }
    }

    fn sync_session_window(&mut self) {
        let scale = self.viewer.ui_scale();
        self.viewer
            .session
            .set_window(self.viewer.window_width / scale, self.viewer.window_height / scale);
    }

    fn resize(&mut self, w: f32, h: f32) {
        if (self.viewer.window_width - w).abs() > 0.5
            || (self.viewer.window_height - h).abs() > 0.5
        {
            self.viewer.window_width = w;
            self.viewer.window_height = h;
            self.sync_session_window();
        }
    }

    fn handle_bootstrap(&mut self) -> bool {
        let mut changed = false;
        while let Ok(event) = self.rx.try_recv() {
            match event {
                BootstrapMsg::ImageReady(rgba, w, h) => self.viewer.set_image(rgba, w, h),
                BootstrapMsg::DictReady(db) => self.viewer.db = Some(db),
                BootstrapMsg::DeinflectReady(d) => self.viewer.deinflector = Some(d),
                BootstrapMsg::Results(annotations) => self.viewer.apply_ocr_batch(annotations),
                BootstrapMsg::Retuned(annotations) => {
                    self.viewer.apply_retune(annotations);
                    self.viewer.det_busy = false;
                }
            }
            changed = true;
        }
        changed
    }

    fn reset_manual(&mut self) {
        self.manual_edit = TextEdit::new("");
        *self.manual_text.borrow_mut() = String::new();
    }

    fn handle_action(&mut self, action: OverlayAction, tx: &mut Tx) {
        match action {
            OverlayAction::Lookup { line, char } => {
                self.reset_manual();
                self.dict_scroll = 0.0;
                self.viewer.tap_glyph(line, char);
            }
            OverlayAction::Alternatives { line, char } => {
                self.reset_manual();
                self.viewer.open_alternatives(line, char);
            }
            OverlayAction::Candidate { ch, .. } => {
                if let Some(c) = ch.chars().next() {
                    self.viewer.select_alternative(c);
                }
                self.reset_manual();
            }
            OverlayAction::Manual {
                line,
                char,
                text,
            } => {
                if let Some(c) = text.trim().chars().next() {
                    self.viewer.manual_correction(line, char, c);
                }
                self.reset_manual();
            }
            OverlayAction::ClosePanel => {
                let effects = self.viewer.session.close_panel();
                if self.viewer.apply_effects(effects) {
                    tx.quit();
                }
                self.reset_manual();
            }
            OverlayAction::TapAway => {
                if self.viewer.close_layer() {
                    tx.quit();
                }
                self.reset_manual();
            }
            OverlayAction::ToggleDiff => self.viewer.toggle_diff(),
            OverlayAction::Copy { text, label } => {
                let _ = label;
                if let Err(e) = crate::settings_window::copy_to_clipboard(&text) {
                    self.viewer.show_toast(format!("Could not copy: {e}"));
                } else {
                    self.viewer
                        .show_toast(copy_targets::copied_confirmation(&text));
                }
            }
            OverlayAction::ToggleBookmark { term } => self.toggle_bookmark(&term),
            OverlayAction::LongPressCopy { line, char } => {
                let targets = self.viewer.neighbour_copy_menu(line, char);
                if !targets.is_empty() {
                    self.copy_menu = Some(targets);
                }
            }
            OverlayAction::Pan { dx, dy } => {
                self.viewer.camera.tx += dx;
                self.viewer.camera.ty += dy;
                self.viewer.is_zooming = true;
                self.viewer.zoom_idle_frames = 0;
            }
            OverlayAction::Zoom { factor, x, y } => {
                self.viewer.zoom_by(factor, x, y);
            }
        }
    }

    fn toggle_bookmark(&mut self, term_or_key: &str) {
        // Session lookup entries first (shared lookup path).
        if self.viewer.session.current_lookup.as_ref().is_some_and(|lookup| {
            lookup
                .entries
                .iter()
                .any(|entry| bookmark_matches(entry, term_or_key))
        }) {
            self.viewer.toggle_bookmark_action(term_or_key);
            return;
        }
        // Desktop search results carry their own bookmark candidates.
        let Some(index) = self
            .search_results
            .iter()
            .position(|entry| bookmark_matches(entry, term_or_key))
        else {
            self.viewer.toggle_bookmark_action(term_or_key);
            return;
        };
        let Some(candidate) = self.search_results[index].bookmark.clone() else {
            self.viewer
                .show_toast(format!("Cannot bookmark {term_or_key}"));
            return;
        };
        let saved = !self.search_results[index].bookmark_saved;
        if let Some(db) = self.viewer.db.clone() {
            let current = bookmarks::is_bookmarked(&db, &candidate.key()).unwrap_or(false);
            if current != saved {
                let _ = bookmarks::toggle_bookmark(&db, &candidate);
            }
        }
        for entry in &mut self.search_results {
            if entry
                .bookmark
                .as_ref()
                .is_some_and(|b| b.key() == candidate.key())
            {
                entry.bookmark_saved = saved;
            }
        }
        self.viewer.session.invalidate_lookup_cache();
        self.viewer.show_toast(if saved {
            format!("Bookmarked {}", candidate.kanji)
        } else {
            format!("Removed {}", candidate.kanji)
        });
    }

    fn secondary_press(&mut self, p: rune::PointerPress, tx: &mut Tx) {
        let scale = self.viewer.ui_scale();
        let lx = p.x / scale;
        let ly = p.y / scale;
        let camera = self.viewer.camera;
        let (ix, iy) = self.viewer.session.image_from_screen(lx, ly, &camera);
        if let Some((line, char)) = self.viewer.session.nearest_glyph(ix, iy, scale) {
            let mut targets = self.viewer.copy_targets_at(line, char);
            if targets.is_empty() {
                targets = self.viewer.neighbour_copy_menu(line, char);
            }
            if !targets.is_empty() {
                self.copy_menu = Some(targets);
                return;
            }
        }
        self.back(tx);
    }

    fn choose_copy_target(&mut self, index: usize) {
        let target = self
            .copy_menu
            .as_ref()
            .and_then(|targets| targets.get(index).cloned());
        self.copy_menu = None;
        if let Some(target) = target {
            self.viewer.copy_target(&target);
        }
    }

    fn open_search(&mut self) {
        self.search_open = true;
        self.search_edit = TextEdit::new("");
        self.search_results.clear();
        self.search_status.clear();
    }

    fn close_search(&mut self) {
        self.search_open = false;
        self.search_results.clear();
        self.search_status.clear();
    }

    fn refresh_search(&mut self) {
        let query = self.search_edit.text.trim().to_string();
        if query.is_empty() {
            self.search_results.clear();
            self.search_status.clear();
            return;
        }
        let db = self.viewer.db.clone();
        let Some(db) = db else {
            self.search_results.clear();
            self.search_status = "Dictionary database not loaded yet".to_string();
            return;
        };
        let result = if self.search_en_to_jp {
            search_definitions(&db, &query, jpdict_core::data::gloss::RESULT_LIMIT)
                .map_err(|e| e.to_string())
        } else {
            let deinf = self
                .viewer
                .deinflector
                .clone()
                .unwrap_or_else(|| Arc::new(Deinflector::empty()));
            Ok(jpdict_core::lookup::lookup_text(&db, &deinf, &query)
                .map(|outcome| outcome.matches)
                .unwrap_or_default())
        };
        match result {
            Ok(entries) => {
                self.search_status = if entries.is_empty() {
                    "No results found".to_string()
                } else {
                    format!("{} result(s)", entries.len())
                };
                self.search_results = entries;
            }
            Err(e) => {
                self.search_results.clear();
                self.search_status = format!("Search error: {e}");
            }
        }
    }

    /// Run a manual search through the host search overlay (also used in
    /// tests to exercise EN→JP gloss search).
    #[allow(dead_code)]
    pub fn run_search(&mut self, query: &str, en_to_jp: bool) {
        self.search_open = true;
        self.search_en_to_jp = en_to_jp;
        self.search_edit = TextEdit::new(query);
        self.refresh_search();
    }

    fn back(&mut self, tx: &mut Tx) {
        tx.instant();
        if self.search_open {
            self.close_search();
            return;
        }
        if self.copy_menu.take().is_some() {
            return;
        }
        if self.viewer.close_layer() {
            tx.quit();
        }
        self.held = None;
        self.repeat_count = 0;
        self.reset_manual();
    }

    fn confirm(&mut self, tx: &mut Tx) {
        if self.search_open {
            self.refresh_search();
            return;
        }
        match self.viewer.session.panel {
            Panel::Alternatives => {
                let effects = self.viewer.session.close_panel();
                if self.viewer.apply_effects(effects) {
                    tx.quit();
                }
                self.reset_manual();
            }
            Panel::Lookup => {
                if let Some((li, ci)) = self.viewer.session.current_cursor() {
                    self.reset_manual();
                    self.viewer.open_alternatives(li, ci);
                }
            }
            Panel::Closed => {
                if let Some((li, ci)) = self.viewer.session.current_cursor() {
                    self.reset_manual();
                    self.viewer.tap_glyph(li, ci);
                }
            }
        }
    }

    fn navigate(&mut self, action: GamepadAction, tx: &mut Tx) {
        if self.viewer.session.panel == Panel::Alternatives {
            self.viewer.navigate_alternatives(action);
            return;
        }
        self.viewer.session.navigate(action);
        if let Some((li, ci)) = self.viewer.session.current_cursor() {
            self.viewer.ensure_cursor_visible(li, ci);
            if self.viewer.session.panel == Panel::Lookup {
                self.viewer.tap_glyph(li, ci);
            }
            tx.scroll_into_view(format!("neighbor-selected-{li}-{ci}"));
        }
        self.held = Some((action, Instant::now()));
        self.repeat_count = 0;
    }

    /// A navigation key came back up: stop hold-to-repeat.
    fn key_released(&mut self, e: &KeyEvent) -> bool {
        let nav = match &e.key {
            Key::Up | Key::Down | Key::Left | Key::Right => true,
            Key::Text(t) => matches!(
                t.chars().next(),
                Some('w' | 'a' | 's' | 'd' | 'h' | 'j' | 'k' | 'l' | 'u' | 'e' | 'f' | 'm' | 'c')
            ),
            _ => false,
        };
        if nav {
            self.held = None;
            self.repeat_count = 0;
            true
        } else {
            false
        }
    }

    fn scroll_dict(&mut self, tx: &mut Tx, delta: f32) {
        self.dict_scroll = (self.dict_scroll + delta).max(0.0);
        tx.scroll_to_y("dict_scroll", self.dict_scroll);
    }

    fn tune(&mut self, param: DetParam, delta: f32) {
        self.viewer.adjust_det_tuning(param, delta);
        self.viewer.det_busy = true;
        if let Ok(tx) = self.worker_tx.lock() {
            let _ = tx.send(WorkerCmd::Tune(TuneCmd {
                thresh: self.viewer.det_thresh,
                unclip: self.viewer.det_unclip,
            }));
        }
    }

    fn tune_reset(&mut self) {
        self.viewer.reset_det_tuning();
        self.viewer.det_busy = true;
        if let Ok(tx) = self.worker_tx.lock() {
            let _ = tx.send(WorkerCmd::Tune(TuneCmd {
                thresh: self.viewer.det_thresh,
                unclip: self.viewer.det_unclip,
            }));
        }
    }

    fn key(&mut self, e: &KeyEvent, tx: &mut Tx) -> bool {
        tx.instant();
        if self.search_open {
            match &e.key {
                Key::Escape | Key::Backspace => {
                    self.close_search();
                    return true;
                }
                Key::Enter => {
                    self.refresh_search();
                    return true;
                }
                _ => return false,
            }
        }
        // Let the shared manual correction text field receive typing.
        if self.viewer.session.panel == Panel::Alternatives && self.manual_edit.focused {
            if matches!(e.key, Key::Escape) {
                self.back(tx);
                return true;
            }
            return false;
        }
        let key = &e.key;
        match key {
            Key::Escape | Key::Backspace => {
                self.back(tx);
                return true;
            }
            Key::Enter => {
                self.confirm(tx);
                return true;
            }
            Key::Text(t) => {
                let c = t.chars().next().unwrap_or('\0');
                match c {
                    'q' => {
                        self.back(tx);
                        return true;
                    }
                    '/' => {
                        self.open_search();
                        return true;
                    }
                    ' ' => {
                        self.confirm(tx);
                        return true;
                    }
                    'l' | 'd' | 'h' | 'a' | 'j' | 's' | 'k' | 'w' => {
                        let action = match c {
                            'l' | 'd' => GamepadAction::NavigateRight,
                            'h' | 'a' => GamepadAction::NavigateLeft,
                            'j' | 's' => GamepadAction::NavigateDown,
                            _ => GamepadAction::NavigateUp,
                        };
                        if matches!(self.held, Some((held, _)) if held == action) {
                            return true;
                        }
                        self.navigate(action, tx);
                        return true;
                    }
                    'u' | 'e' | 'f' => {
                        self.scroll_dict(tx, -120.0);
                        return true;
                    }
                    'm' | 'c' => {
                        self.scroll_dict(tx, 120.0);
                        return true;
                    }
                    '[' => {
                        self.tune(DetParam::Unclip, -0.05);
                        return true;
                    }
                    ']' => {
                        self.tune(DetParam::Unclip, 0.05);
                        return true;
                    }
                    '-' | '_' => {
                        self.tune(DetParam::Threshold, -0.01);
                        return true;
                    }
                    '=' | '+' => {
                        self.tune(DetParam::Threshold, 0.01);
                        return true;
                    }
                    'r' | 'R' => {
                        self.tune_reset();
                        return true;
                    }
                    _ => {}
                }
            }
            Key::Function(1) => {
                self.viewer.toggle_det_hud();
                return true;
            }
            Key::Up => {
                self.navigate(GamepadAction::NavigateUp, tx);
                return true;
            }
            Key::Down => {
                self.navigate(GamepadAction::NavigateDown, tx);
                return true;
            }
            Key::Left => {
                self.navigate(GamepadAction::NavigateLeft, tx);
                return true;
            }
            Key::Right => {
                self.navigate(GamepadAction::NavigateRight, tx);
                return true;
            }
            _ => {}
        }
        false
    }
}

fn zoom_wheel(s: &mut ViewerApp, e: WheelEvent, tx: &mut Tx) -> bool {
    let dy = if e.precise { e.dy / 40.0 } else { e.dy };
    if dy == 0.0 {
        return false;
    }
    tx.instant();
    let factor = if dy > 0.0 { 1.1 } else { 0.9 };
    s.viewer.zoom_by(factor, e.x, e.y);
    true
}

fn app_view(s: &ViewerApp, _cx: &mut Cx<ViewerApp>) -> El {
    let theme = theme::overlay_theme();
    let ui_scale = s.viewer.ui_scale();
    let logical_w = s.viewer.logical_width();
    let logical_h = s.viewer.logical_height();
    let actions = ActionSink::from_queue(&s.actions);
    let surface = s
        .viewer
        .view(s, &actions)
        .w(logical_w)
        .h(logical_h)
        .on_wheel(zoom_wheel);
    let mut root = el()
        .key("viewer-root")
        .w_full()
        .h_full()
        .fill(theme.bg)
        .clip_rounded(0.0)
        .transition(Transition::none())
        .child(
            surface
                .absolute(0.0, 0.0)
                .w(logical_w)
                .h(logical_h)
                .scale(ui_scale)
                .origin(0.0, 0.0)
                .transition(Transition::none()),
        );

    if s.viewer.det_hud_visible {
        root = root.child(
            el().key("det_hud")
                .absolute(8.0, 8.0)
                .padding(6.0)
                .radius(6.0)
                .fill(theme.card)
                .child(
                    text(s.viewer.det_hud_text())
                        .font(theme::typography::SECTION)
                        .color(theme.text),
                ),
        );
    }

    if s.search_open {
        root = root.child(search_overlay(s, &actions));
    }
    if let Some(targets) = &s.copy_menu {
        root = root.child(copy_menu_overlay(s, targets, &theme));
    }

    root.accepts_extensions(&["jpg", "jpeg", "png", "jxl", "webp"])
        .on_layout(|s: &mut ViewerApp, [_, _, w, h]| {
            s.resize(w, h);
        })
        .on_drop_files(|s: &mut ViewerApp, files, _tx| {
            if let Some(path) = files.first() {
                s.reload_image(path.clone());
            }
        })
        .on_secondary_press(|s: &mut ViewerApp, p, tx| s.secondary_press(p, tx))
        .on_key_up(|s: &mut ViewerApp, e, _tx| s.key_released(e))
}

fn modal_panel(theme: &theme::Theme, key: &str, width: f32, children: Vec<El>) -> El {
    widgets::modal_scrim(
        el()
            .key(key)
            .w(width)
            .max_w(width)
            .padding(16.0)
            .gap(10.0)
            .radius(theme::radius::MODAL)
            .fill(theme.card)
            .border(1.0, theme.card_border)
            .children(children),
    )
}

fn small_action_button(theme: &theme::Theme, accent: Color, key: &str, label: &str, active: bool) -> El {
    el()
        .key(key.to_string())
        .role("button")
        .label(label.to_string())
        .padding(8.0)
        .radius(theme::radius::BUTTON)
        .fill(if active { accent } else { theme.control_off })
        .center()
        .child(
            text(label.to_string())
                .font(theme::typography::BUTTON)
                .color(if active { theme.knob } else { theme.text }),
        )
}

fn search_overlay(s: &ViewerApp, actions: &ActionSink<OverlayAction>) -> El {
    let theme = theme::app_theme(true);
    let accent = theme::app_accent(0, true);
    let field = rune::text_input(&s.search_edit, theme::typography::BODY)
        .key("search-query")
        .single_line()
        .placeholder("Search Japanese or English", theme.text_secondary)
        .color(theme.text)
        .on_edit(|s: &mut ViewerApp| &mut s.search_edit);
    let field = widgets::field_chrome(field, &theme);
    let mut children: Vec<El> = Vec::new();
    children.push(
        row()
            .w_full()
            .items_center()
            .gap(8.0)
            .child(
                text("Manual lookup")
                    .font(theme::typography::TITLE)
                    .color(theme.text)
                    .grow(1.0),
            )
            .child(
                el()
                    .key("search-close")
                    .role("button")
                    .label("Close")
                    .size(32.0, 32.0)
                    .radius(16.0)
                    .fill(theme.control_off)
                    .center()
                    .on_press(|s: &mut ViewerApp, _tx: &mut Tx| s.close_search())
                    .child(
                        text("×")
                            .font(theme::typography::TITLE)
                            .color(theme.text),
                    ),
            ),
    );
    let jp_btn = small_action_button(&theme, accent, "search-jp", "JP → EN", !s.search_en_to_jp)
        .on_press(|s: &mut ViewerApp, _tx: &mut Tx| {
            s.search_en_to_jp = false;
            s.refresh_search();
        });
    let en_btn = small_action_button(&theme, accent, "search-en", "EN → JP", s.search_en_to_jp)
        .on_press(|s: &mut ViewerApp, _tx: &mut Tx| {
            s.search_en_to_jp = true;
            s.refresh_search();
        });
    children.push(row().w_full().items_center().gap(8.0).child(field.grow(1.0)).child(
        el()
            .key("search-submit")
            .role("button")
            .label("Search")
            .size(74.0, theme::control::FIELD_HEIGHT)
            .radius(theme::radius::BUTTON)
            .fill(accent)
            .center()
            .on_press(|s: &mut ViewerApp, _tx: &mut Tx| s.refresh_search())
            .child(
                text("Search")
                    .font(theme::typography::BUTTON_STRONG)
                    .color(theme.knob),
            ),
    ));
    children.push(
        row()
            .w_full()
            .gap(8.0)
            .child(jp_btn.grow(1.0))
            .child(en_btn.grow(1.0)),
    );
    if !s.search_status.is_empty() {
        children.push(
            text(s.search_status.clone())
                .font(theme::typography::SECTION)
                .color(theme.text_secondary)
                .w_full()
                .wrap(),
        );
    }
    let opts = EntryOptions {
        show_pitch: s.viewer.session.show_pitch,
        show_bookmark: true,
        text_width: 420.0,
        ..EntryOptions::default()
    };
    let result_cards: Vec<El> = s
        .search_results
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            entry::entry_card(entry, &theme, &opts, actions)
                .key(format!("search-entry-{i}"))
        })
        .collect();
    children.push(
        col()
            .key("search-results")
            .w_full()
            .h(420.0)
            .gap(8.0)
            .scroll(ScrollSpec::default())
            .children(result_cards),
    );
    modal_panel(&theme, "search-modal", 460.0, children)
}

fn copy_menu_overlay(
    s: &ViewerApp,
    targets: &[CopyTarget],
    theme: &theme::Theme,
) -> El {
    let accent = theme::app_accent(0, true);
    let mut children = vec![
        text("Copy")
            .font(theme::typography::MODAL_TITLE)
            .color(theme.text)
            .w_full(),
    ];
    for (index, target) in targets.iter().enumerate() {
        let label = target.label.clone();
        let value = target.value.clone();
        children.push(
            el()
                .key(format!("copy-target-{index}"))
                .role("button")
                .label(label.clone())
                .w_full()
                .min_h(theme::control::BUTTON_MIN_HEIGHT)
                .padding(10.0)
                .radius(theme::radius::BUTTON)
                .fill(theme.control_off)
                .center()
                .on_press(move |s: &mut ViewerApp, _tx: &mut Tx| {
                    s.choose_copy_target(index);
                })
                .child(
                    col().gap(2.0).items_center().child(
                        text(label)
                            .font(theme::typography::BUTTON)
                            .color(theme.text),
                    ).child(
                        text(value)
                            .font(theme::typography::SECTION)
                            .color(theme.text_secondary),
                    ),
                ),
        );
    }
    children.push(
        el()
            .key("copy-cancel")
            .role("button")
            .label("Cancel")
            .w_full()
            .padding(10.0)
            .radius(theme::radius::BUTTON)
            .fill(accent)
            .center()
            .on_press(move |s: &mut ViewerApp, _tx: &mut Tx| {
                s.copy_menu = None;
            })
            .child(
                text("Cancel")
                    .font(theme::typography::BUTTON)
                    .color(theme.knob),
            ),
    );
    let _ = s;
    modal_panel(theme, "copy-menu", 320.0, children)
}

fn app_poll(s: &mut ViewerApp, _t: f64, tx: &mut Tx) -> bool {
    let mut changed = s.handle_bootstrap();
    let queued = s.actions.take();
    if !queued.is_empty() {
        for action in queued {
            s.handle_action(action, tx);
        }
        changed = true;
    }
    if s.viewer.expire_toast() {
        changed = true;
    }
    if s.viewer.zoom_idle_frames > 3 {
        s.viewer.is_zooming = false;
    }
    s.viewer.zoom_idle_frames = s.viewer.zoom_idle_frames.saturating_add(1);

    // Hold-to-repeat for the viewer's navigation keys (settings-driven delay
    // and rate, defaulting to the shared gamepad schema values).
    if let Some((action, started)) = s.held {
        let elapsed = started.elapsed();
        if elapsed >= Duration::from_millis(s.repeat_delay_ms) {
            let due = ((elapsed.as_millis() - s.repeat_delay_ms as u128)
                / s.repeat_interval_ms.max(1) as u128) as u64;
            if due > s.repeat_count {
                s.repeat_count = due;
                s.navigate(action, tx);
                s.held = Some((action, started));
                changed = true;
            }
        } else {
            s.repeat_count = 0;
        }
    }

    if changed {
        tx.instant();
    }
    tx.wake_after(Duration::from_millis(16));
    changed
}

/// Run the viewer window. `size` is the image's pixel size, which becomes the
/// window's point size so the screenshot maps 1:1 on a scale-1 display.
pub fn run(
    init: impl FnOnce() -> ViewerApp + 'static,
    size: (f32, f32),
    face: FontFace,
) -> anyhow::Result<()> {
    static FONTS: &[&[u8]] = &jpdict_ui::fonts::FONTS;
    let spec = AppSpec::<ViewerApp> {
        title: "Instant JP Dict".into(),
        size,
        fonts: FONTS,
        families: jpdict_ui::fonts::families_for(face),
        poll: Some(app_poll),
        on_key: Some(|s: &mut ViewerApp, e, tx| s.key(e, tx)),
        ..AppSpec::new(
            "Instant JP Dict",
            size,
            || unreachable!("ViewerApp is built by App::init"),
            app_view,
        )
    };
    rune::App::new(spec)
        .init(init)
        .try_run()
        .map_err(|e| anyhow!(e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jpdict_core::data::db::DictionaryDatabase;
    use jpdict_core::data::models::DictionaryEntry;
    use jpdict_core::models::FormattedHeadword;
    use jpdict_core::models::FormattedReadingGroup;
    use jpdict_core::models::FormattedSense;
    use jpdict_core::models::FormattedSenseGroup;
    use jpdict_core::util::deinflector::Deinflector;
    use jpdict_ui::action::ActionQueue;

    fn sample_entry() -> FormattedEntry {
        FormattedEntry {
            term: "食べる".into(),
            reading_groups: vec![FormattedReadingGroup {
                reading: "たべる".into(),
                headwords: vec![FormattedHeadword {
                    kanji: "食べる".into(),
                    onyomi: None,
                    kunyomi: None,
                }],
                sense_groups: vec![FormattedSenseGroup {
                    tags: vec!["v1".into()],
                    senses: vec![FormattedSense {
                        index: 1,
                        nodes: vec![
                            DefinitionNode::Text("to eat; ".into()),
                            DefinitionNode::Ruby {
                                term: "食べる".into(),
                                reading: "たべる".into(),
                            },
                            DefinitionNode::Tag { text: "v1".into() },
                            DefinitionNode::Example(ExampleNode {
                                japanese: Some("ご飯を食べる。".into()),
                                english: Some("to eat a meal".into()),
                                ..Default::default()
                            }),
                        ],
                    }],
                    is_forms: false,
                    header: Vec::new(),
                    trailing: Vec::new(),
                }],
                is_kanji_entry: false,
                pitch_positions: vec![1],
                render_senses: true,
            }],
            deinflection: Some(DeinflectionChain {
                surface: "食べた".into(),
                steps: vec!["past".into()],
            }),
            dictionary_name: Some("Jitendex".into()),
            bookmark: Some(BookmarkCandidate {
                kanji: "食べる".into(),
                reading: "たべる".into(),
                dictionary_name: "Jitendex".into(),
                definitions_text: "to eat".into(),
            }),
            bookmark_saved: false,
        }
    }

    fn test_viewer() -> OcrViewer {
        let mut viewer = OcrViewer::new_empty(1280.0, 720.0, FontFace::Sans);
        viewer.apply_settings(&AppSettings::default());
        viewer
    }

    fn attach_test_db(viewer: &mut OcrViewer) -> Arc<DictionaryDatabase> {
        let db = Arc::new(DictionaryDatabase::open_in_memory().expect("in-memory db"));
        let dict_id = db
            .insert_dictionary_with("TestDict", 0, false, None)
            .unwrap();
        let entries = vec![DictionaryEntry {
            id: 0,
            kanji: "食べる".into(),
            reading: "たべる".into(),
            definitions: r#"["v1",["to eat","to consume"]]"#.into(),
            rules: "v1".into(),
            popularity: 10,
            dictionary_id: dict_id,
            onyomi: None,
            kunyomi: None,
            jlpt: None,
        }];
        db.insert_entries_with_gloss(&entries, true).unwrap();
        db.set_dictionary_gloss_indexed(dict_id, true).unwrap();
        let deinf = Arc::new(Deinflector::empty());
        viewer.db = Some(Arc::clone(&db));
        viewer.deinflector = Some(deinf);
        db
    }

    fn test_annotations() -> Vec<DetectedAnnotation> {
        let mut line = LineResult {
            text: "食べる".into(),
            char_boxes: vec![
                BoundingBox::new(0, 0, 20, 20, 1.0),
                BoundingBox::new(20, 0, 20, 20, 1.0),
                BoundingBox::new(40, 0, 20, 20, 1.0),
            ],
            alternatives: vec![
                vec![('食', 1.0), ('喰', 0.5)],
                vec![('べ', 1.0)],
                vec![('る', 1.0)],
            ],
            ..LineResult::default()
        };
        line.raw_alternatives = line.alternatives.clone();
        vec![DetectedAnnotation {
            bbox: BoundingBox::new(0, 0, 60, 20, 1.0),
            quad: None,
            line: Some(line),
        }]
    }

    #[test]
    fn panel_metrics_follow_the_1280_logical_grid() {
        let mut viewer = OcrViewer::new_empty(1280.0, 720.0, FontFace::Sans);
        assert!((viewer.ui_scale() - 1.0).abs() < 1e-6);
        assert!((viewer.logical_width() - 1280.0).abs() < 1e-6);
        assert!((viewer.logical_height() - 720.0).abs() < 1e-6);

        viewer.window_width = 1920.0;
        viewer.window_height = 1080.0;
        assert!((viewer.ui_scale() - 1.5).abs() < 1e-6);

        viewer.window_width = 2560.0;
        assert!((viewer.ui_scale() - 2.0).abs() < 1e-6);
    }

    #[test]
    fn blank_gap_placeholder_is_the_reversible_one() {
        assert_eq!(GAP_CHAR, '\u{25CC}');
    }

    #[test]
    fn shared_entry_card_lays_out_with_bookmark_star() {
        let theme = theme::overlay_theme();
        let (sink, _queue) = ActionSink::queue();
        struct EntryState {
            entry: FormattedEntry,
            theme: theme::Theme,
            sink: ActionSink<OverlayAction>,
        }
        fn view(s: &EntryState, _cx: &mut Cx<EntryState>) -> El {
            let opts = EntryOptions {
                show_pitch: true,
                show_bookmark: true,
                text_width: 300.0,
                ..EntryOptions::default()
            };
            entry::entry_view(&s.entry, &s.theme, &opts, &s.sink)
                .w(300.0)
        }
        let state = EntryState {
            entry: sample_entry(),
            theme,
            sink,
        };
        let mut rt = rune::Runtime::new(state, view, (300.0, 900.0), rune::Env::new(true, 1.0));
        rt.frame(0.0);
        assert!(rt.find("bookmark-食べる｜たべる｜Jitendex").is_some());
    }

    #[test]
    fn tapping_a_glyph_runs_shared_lookup_with_kanji_entries() {
        let mut viewer = test_viewer();
        attach_test_db(&mut viewer);
        viewer.apply_ocr_batch(test_annotations());
        viewer.tap_glyph(0, 0);
        let snapshot = viewer.session.view_snapshot();
        assert!(snapshot.lookup.is_some());
        let lookup = snapshot.lookup.unwrap();
        assert_eq!(lookup.word, "食べる");
        assert_eq!(lookup.max_len, 3);
        assert!(lookup.entries.iter().any(|e| e.term == "食べる"));
        assert_eq!(lookup.entries.len(), 1);
        assert!(!lookup.entries[0].bookmark_saved);
    }

    #[test]
    fn bookmark_toggle_updates_star_state_and_persists() {
        let mut viewer = test_viewer();
        let db = attach_test_db(&mut viewer);
        viewer.apply_ocr_batch(test_annotations());
        viewer.tap_glyph(0, 0);
        let key = viewer
            .session
            .current_lookup
            .as_ref()
            .unwrap()
            .entries[0]
            .bookmark
            .as_ref()
            .unwrap()
            .key();
        viewer.toggle_bookmark_action(&format!(
            "{}｜{}｜{}",
            key.kanji, key.reading, key.dictionary_name
        ));
        let saved = viewer.session.current_lookup.as_ref().unwrap().entries[0].bookmark_saved;
        assert!(saved, "bookmark star should turn saved");
        assert!(bookmarks::is_bookmarked(&db, &key).unwrap());
        assert_eq!(viewer.session.lookup_cache_len(), 0);
        // Toggling again removes it.
        viewer.toggle_bookmark_action(&key.kanji);
        assert!(!viewer.session.current_lookup.as_ref().unwrap().entries[0].bookmark_saved);
        assert!(!bookmarks::is_bookmarked(&db, &key).unwrap());
    }

    #[test]
    fn blank_tap_opens_alternatives_and_manual_correction_updates_line() {
        let mut viewer = test_viewer();
        attach_test_db(&mut viewer);
        let mut ann = test_annotations();
        ann[0].line.as_mut().unwrap().text = "𠮟る".into();
        // Rebuild a line with a blank placeholder at char 0.
        let line = ann[0].line.as_mut().unwrap();
        line.text = format!("{GAP_CHAR}る");
        line.char_boxes.truncate(2);
        line.alternatives.truncate(2);
        line.alternatives[0] = vec![('食', 0.9), ('喰', 0.4)];
        line.raw_alternatives = line.alternatives.clone();
        viewer.apply_ocr_batch(ann);
        viewer.tap_glyph(0, 0);
        assert_eq!(viewer.session.panel, Panel::Alternatives);
        let alt = viewer.session.alternatives_ui_state(None, None).unwrap();
        assert!(alt.candidates.len() >= 2);
        viewer.manual_correction(0, 0, '喰');
        assert_eq!(viewer.session.lines[0].text.chars().next(), Some('喰'));
        assert_eq!(viewer.session.panel, Panel::Lookup);
    }

    #[test]
    fn copy_targets_menu_and_copy_effect_through_host() {
        let mut viewer = test_viewer();
        attach_test_db(&mut viewer);
        viewer.apply_ocr_batch(test_annotations());
        viewer.tap_glyph(0, 0);
        let menu = viewer.neighbour_copy_menu(0, 0);
        assert!(menu.iter().any(|t| t.label == "Copy highlight"));
        assert!(menu.iter().any(|t| t.label == "Copy word"));
        let targets = viewer.copy_targets_at(0, 0);
        assert_eq!(targets[0].value, "食べる");
        // Effects are applied without needing a clipboard tool in tests.
        let effects = copy_target_effects(&targets[0]);
        assert!(matches!(effects[0], SessionEffect::Clipboard { .. }));
        assert!(matches!(effects[1], SessionEffect::Toast { .. }));
    }

    #[test]
    fn gloss_search_finds_english_definitions() {
        let mut viewer = test_viewer();
        attach_test_db(&mut viewer);
        let app = ViewerApp::new(
            viewer,
            std::sync::mpsc::channel().1,
            std::sync::mpsc::channel().0,
        );
        let mut app = app;
        app.run_search("eat", true);
        assert!(app.search_results.iter().any(|e| e.term == "食べる"));
        app.run_search("たべる", false);
        assert!(!app.search_results.is_empty());
        assert!(app.search_results.iter().any(|e| {
            e.term == "食べる"
                || e.reading_groups.iter().any(|g| g.reading == "たべる")
        }));
    }


    #[test]
    fn overlay_model_uses_shared_side_column_and_session_panels() {
        let mut viewer = test_viewer();
        attach_test_db(&mut viewer);
        viewer.apply_ocr_batch(test_annotations());
        viewer.tap_glyph(0, 0);
        let model = viewer.build_overlay_model();
        assert_eq!(model.panel, Some(PanelKind::Lookup));
        assert_eq!(model.lookup.as_ref().unwrap().entries.len(), 1);
        let layout = viewer.build_overlay_layout();
        assert!(matches!(layout.sheet_style, SheetStyle::SideColumn { .. }));
        assert_eq!(layout.zoom_mode, ZoomMode::Relayout);
        // The action sink built from a queue receives UI actions.
        let (sink, queue): (ActionSink<OverlayAction>, ActionQueue<OverlayAction>) =
            ActionSink::queue();
        let _ = (&sink, &queue);
        assert!(!viewer.show_diff_button);
        viewer.show_diff_button = true;
        viewer.toggle_diff();
        assert!(viewer.diff_active);
    }
}
