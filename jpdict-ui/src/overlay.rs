//! Shared overlay composition: glyph world + sheet + neighbours + status +
//! toast + diff/back chrome.
//!
//! The overlay is always dark (`theme::overlay_theme()`). Host seams are
//! explicit in [`OverlayLayout`]: touch vs pointer input, mobile bottom/top
//! sheet vs desktop side column, composited pinch transform vs crisp relayout,
//! safe-area/keyboard/status-bar insets, and host-supplied `Pixels` resources.


use rune::tok::Theme;
use rune::{
    el, row, text, El, MagnifyHandler, Pixels, TextStyle, Tx, TxHandler, WheelHandler,
};
use serde::{Deserialize, Serialize};

use crate::action::{ActionSink, OverlayAction};
use crate::alternatives::{
    self, AlternativesModel, AlternativesPreview, ManualInput,
};
use crate::glyph::{
    self, BoxStyle, CameraState, DragTracker, GlyphFitMode, GlyphLayerModel, GlyphLayerOptions,
    GlyphLine, GlyphSelection, ZoomMode,
};
use crate::lookup::{lookup_panel, LookupPanelModel, PanelPlacement};
use crate::neighbors::{neighbors_strip, NeighborsLayout, NeighborsModel};
use crate::theme::{self, InputKind, Orientation, SheetStyle};
use crate::widgets;

/// Active panel kind (mobile JSON uses `"lookup"` / `"alternatives"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PanelKind {
    Lookup,
    Alternatives,
}

/// Serde-friendly overlay snapshot model. Matches the mobile UI state JSON
/// shape for lines/selection/lookup/alternatives/neighbours/panel/status/toast
/// while carrying native rich entries through [`LookupPanelModel`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct OverlayModel {
    pub generation: u64,
    pub status: String,
    /// `0..=1` progress, or a negative value when no determinate progress.
    pub progress: f32,
    pub loading: bool,
    pub density: f32,
    pub status_bar_height: f32,
    pub image_width: u32,
    pub image_height: u32,
    pub lines: Vec<GlyphLine>,
    pub selection: Option<GlyphSelection>,
    pub lookup: Option<LookupPanelModel>,
    pub alternatives: Option<AlternativesModel>,
    pub neighbors: Option<NeighborsModel>,
    pub toast: Option<String>,
    pub panel: Option<PanelKind>,
    pub show_back: bool,
    pub show_diff: bool,
    /// Whether the diff view is currently active (host/view state).
    pub diff: bool,
    /// Screenshot opacity under the scrim (`0..=1`).
    pub overlay_screenshot_alpha: f32,
}

impl Default for OverlayModel {
    fn default() -> Self {
        Self {
            generation: 0,
            status: String::new(),
            progress: -1.0,
            loading: false,
            density: 1.0,
            status_bar_height: 0.0,
            image_width: 0,
            image_height: 0,
            lines: Vec::new(),
            selection: None,
            lookup: None,
            alternatives: None,
            neighbors: None,
            toast: None,
            panel: None,
            show_back: false,
            show_diff: false,
            diff: false,
            overlay_screenshot_alpha: theme::IMAGE_OPACITY,
        }
    }
}

impl OverlayModel {
    pub fn points_per_px(&self) -> f32 {
        1.0 / self.density.max(0.1)
    }

    pub fn image_points(&self) -> (f32, f32) {
        let d = self.density.max(0.1);
        (
            self.image_width as f32 / d,
            self.image_height as f32 / d,
        )
    }

    /// Determinate progress fraction, or `None` when progress is negative or
    /// non-finite.
    pub fn progress_fraction(&self) -> Option<f32> {
        if self.progress.is_finite() && self.progress >= 0.0 {
            Some(self.progress.clamp(0.0, 1.0))
        } else {
            None
        }
    }

    /// Anchor `(line, char)` for the open panel / selection.
    pub fn panel_anchor(&self) -> Option<(usize, usize)> {
        match self.panel {
            Some(PanelKind::Lookup) => self.lookup.as_ref().map(|l| (l.line, l.char)),
            Some(PanelKind::Alternatives) => {
                self.alternatives.as_ref().map(|a| (a.line, a.char))
            }
            None => self.selection.as_ref().map(|s| (s.line, s.char)),
        }
    }

    pub fn is_selected(&self, line: usize, char: usize) -> bool {
        let Some(sel) = &self.selection else {
            return false;
        };
        sel.line == line && char >= sel.char && char < sel.char + sel.length.max(1)
    }

    /// Fallback glyph for the alternatives preview from the OCR lines.
    pub fn glyph_char_at(&self, line: usize, char: usize) -> Option<String> {
        self.lines
            .iter()
            .find(|l| l.index == line)
            .and_then(|l| l.chars.get(char))
            .filter(|c| !c.trim().is_empty())
            .cloned()
    }
}

/// Host-supplied image/preview resources (not part of serde model).
#[derive(Clone, Default)]
pub struct OverlayResources {
    pub image: Option<Pixels>,
    pub diff_image: Option<Pixels>,
    pub preview: Option<AlternativesPreview>,
}

impl std::fmt::Debug for OverlayResources {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OverlayResources")
            .field("image", &self.image.is_some())
            .field("diff_image", &self.diff_image.is_some())
            .field("preview", &self.preview.as_ref().map(|p| (p.line, p.char)))
            .finish()
    }
}

/// Layout and host seams. Not serde state — computed by the host each frame.
#[derive(Clone, Debug)]
pub struct OverlayLayout {
    /// `[top, right, bottom, left]` safe-area insets in points.
    pub safe_area: [f32; 4],
    /// Soft keyboard inset in points (mobile); 0 on desktop.
    pub keyboard_inset: f32,
    /// Host viewport in points.
    pub viewport: (f32, f32),
    /// Host camera state (owned by the view).
    pub camera: CameraState,
    pub zoom_mode: ZoomMode,
    pub sheet_style: SheetStyle,
    pub input: InputKind,
    /// Override the computed sheet height.
    pub panel_height: Option<f32>,
    /// Host-persisted top/bottom sheet side; computed from the tap when None.
    pub panel_at_top: Option<bool>,
    /// Last press y in image points (panel side selection).
    pub tap_y: Option<f32>,
    /// Desktop logical UI scale (1280-grid); 1 on mobile.
    pub ui_scale: f32,
    /// Enable the alternatives manual input row.
    pub allow_manual: bool,
    /// Show bookmark stars in entry cards.
    pub show_bookmark: bool,
    /// Enable long-press copy hooks on neighbours.
    pub long_press_copy: bool,
    /// Optional annotation box overlay.
    pub show_boxes: Option<BoxStyle>,
    pub fit_mode: GlyphFitMode,
    /// Override screenshot opacity (`AppSettings.overlay_screenshot_alpha`).
    pub screenshot_alpha: Option<f32>,
    /// Width of the side panel/column in `SheetStyle::SideColumn` layouts.
    pub side_column_width: f32,
    /// Host-owned persistent pan tracker (survives view rebuilds).
    pub drag_tracker: DragTracker,
}

impl Default for OverlayLayout {
    fn default() -> Self {
        Self {
            safe_area: [0.0; 4],
            keyboard_inset: 0.0,
            viewport: (411.0, 914.0),
            camera: CameraState::default(),
            zoom_mode: ZoomMode::CompositedTransform,
            sheet_style: SheetStyle::BottomSheet,
            input: InputKind::Touch,
            panel_height: None,
            panel_at_top: None,
            tap_y: None,
            ui_scale: 1.0,
            allow_manual: true,
            show_bookmark: true,
            long_press_copy: true,
            show_boxes: None,
            fit_mode: GlyphFitMode::Mobile,
            screenshot_alpha: None,
            side_column_width: theme::sheet::SIDE_COLUMN_WIDTH,
            drag_tracker: DragTracker::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Pure layout helpers
// ---------------------------------------------------------------------------

/// Mobile sheet height: 42% of the image height clamped to 180..440.
pub fn sheet_panel_height(image_h: f32) -> f32 {
    (image_h * theme::sheet::HEIGHT_RATIO)
        .clamp(theme::sheet::MIN_HEIGHT, theme::sheet::MAX_HEIGHT)
}

/// Vertical centre of a character box in image points.
pub fn char_center_y(
    lines: &[GlyphLine],
    line: usize,
    char: usize,
    points_per_px: f32,
) -> Option<f32> {
    let line = lines.iter().find(|l| l.index == line)?;
    let b = line.boxes.get(char)?;
    Some((b[1] + b[3]) * 0.5 * points_per_px)
}

/// Decide whether the sheet opens at the top edge, using the tap point (or the
/// anchor character's box when a non-pointer action opened the panel).
pub fn panel_opens_at_top(
    image_h: f32,
    panel_h: f32,
    bottom_inset: f32,
    tap_y: Option<f32>,
    anchor_center_y: Option<f32>,
) -> bool {
    let anchor = tap_y.or(anchor_center_y);
    anchor.is_some_and(|y| y > image_h - panel_h - bottom_inset - theme::sheet::SIDE_GUARD)
}

/// Status chip y position (mobile formula), considering the open sheet.
pub fn status_chip_y(
    image_h: f32,
    top: f32,
    bottom: f32,
    panel_open: bool,
    panel_top: f32,
    at_top: bool,
) -> f32 {
    if at_top {
        (image_h - bottom - 34.0).max(top + 52.0)
    } else if panel_open {
        (panel_top - 34.0).max(top + 52.0)
    } else {
        (image_h - bottom - 34.0).max(top + 52.0)
    }
}

/// Toast y position (mobile formula), placed above the sheet.
pub fn toast_y(image_h: f32, top: f32, bottom: f32, panel_top: f32, at_top: bool) -> f32 {
    if at_top {
        (image_h - bottom - 64.0).max(top + 60.0)
    } else {
        (panel_top - 64.0).max(top + 60.0)
    }
}

fn apply_overlay_pins(
    el: El,
    style: SheetStyle,
    layout: &OverlayLayout,
    panel_h: f32,
    at_top: bool,
    top: f32,
    bottom: f32,
) -> (PanelPlacement, Option<El>) {
    match style {
        SheetStyle::BottomSheet => {
            let top_pin = if at_top { Some(top) } else { None };
            let bottom_pin = if at_top { None } else { Some(bottom) };
            let placement = PanelPlacement {
                style,
                panel_h,
                at_top,
                top_pin,
                bottom_pin,
                left_pin: None,
                right_pin: None,
                width: None,
                content_width: None,
                scroll_key: None,
            };
            let _ = el;
            (placement, None)
        }
        SheetStyle::SideColumn { right } => {
            let width = layout.side_column_width * layout.ui_scale.max(0.1);
            let placement = PanelPlacement {
                style,
                panel_h: layout.viewport.1.max(1.0),
                at_top: true,
                top_pin: Some(0.0),
                bottom_pin: Some(0.0),
                left_pin: if right { None } else { Some(0.0) },
                right_pin: if right { Some(0.0) } else { None },
                width: Some(width),
                content_width: None,
                scroll_key: Some("dict_scroll".to_string()),
            };
            let _ = (el, panel_h, at_top, top, bottom);
            (placement, None)
        }
    }
}

// ---------------------------------------------------------------------------
// View
// ---------------------------------------------------------------------------

/// Render the full overlay surface.
#[allow(clippy::too_many_arguments)]
pub fn overlay_view(
    model: &OverlayModel,
    layout: &OverlayLayout,
    resources: &OverlayResources,
    manual: Option<ManualInput>,
    theme: &Theme,
    actions: &ActionSink<OverlayAction>,
) -> El {
    let (iw, ih) = model.image_points();
    let pp = model.points_per_px();
    let safe = layout.safe_area;
    let top = model.status_bar_height.max(8.0);
    let bottom = safe[2].max(layout.keyboard_inset.max(0.0));
    let panel_open = model.panel.is_some();

    let sheet_h = layout
        .panel_height
        .unwrap_or_else(|| sheet_panel_height(ih));
    let at_top = if !panel_open {
        false
    } else {
        layout.panel_at_top.unwrap_or_else(|| {
            let anchor_y = model
                .panel_anchor()
                .and_then(|(line, char)| char_center_y(&model.lines, line, char, pp));
            panel_opens_at_top(ih, sheet_h, bottom, layout.tap_y, anchor_y)
        })
    };
    let panel_top = if at_top { top } else { ih - sheet_h - bottom };
    let panel_bottom = panel_top + sheet_h;

    let (placement, _) = apply_overlay_pins(
        el(),
        layout.sheet_style,
        layout,
        sheet_h,
        at_top,
        top,
        bottom,
    );
    let placement = if layout.sheet_style == SheetStyle::BottomSheet {
        PanelPlacement {
            content_width: Some((iw - theme::sheet::PADDING * 2.0).max(1.0)),
            ..placement
        }
    } else {
        PanelPlacement {
            content_width: Some(
                (placement.width.unwrap_or(layout.side_column_width)
                    - theme::sheet::PADDING * 2.0)
                    .max(1.0),
            ),
            ..placement
        }
    };

    // Root: overlay-wide pan (guarded around the open sheet) + wheel/magnify.
    let pan_threshold = match layout.input {
        InputKind::Touch => theme::glyph::PAN_THRESHOLD,
        InputKind::Pointer => 4.0,
    };
    let sheet_style = layout.sheet_style;
    let mut root = el()
        .key("overlay-root")
        .w_full()
        .h_full()
        .on_drag_any({
            let actions = actions.clone();
            let tracker = layout.drag_tracker.clone();
            let threshold = pan_threshold;
            move |d: &mut rune::Drag, _tx: &mut Tx| {
                let guard = if !panel_open || sheet_style != SheetStyle::BottomSheet {
                    None
                } else if at_top {
                    Some((top, panel_bottom + theme::sheet::SIDE_GUARD))
                } else {
                    Some((panel_top - theme::sheet::SIDE_GUARD, ih))
                };
                match d.phase {
                    rune::Phase::Down => {
                        let guarded = guard.is_some_and(|(g0, g1)| {
                            d.start_y >= g0 && d.start_y <= g1
                        });
                        if guarded {
                            tracker.begin_disabled();
                        } else {
                            tracker.begin();
                        }
                    }
                    rune::Phase::Move => {
                        if let Some((dx, dy)) = tracker.step(threshold, d.dx, d.dy) {
                            actions.emit(OverlayAction::Pan { dx, dy });
                        }
                    }
                    rune::Phase::Up => {
                        tracker.end();
                    }
                }
            }
        })
        .on_wheel_handler(WheelHandler::any({
            let actions = actions.clone();
            move |e: rune::WheelEvent, _tx: &mut Tx| {
                if e.dx != 0.0 || e.dy != 0.0 {
                    actions.emit(OverlayAction::Pan {
                        dx: e.dx,
                        dy: e.dy,
                    });
                }
                true
            }
        }))
        .on_magnify_handler(MagnifyHandler::any({
            let actions = actions.clone();
            move |e: rune::MagnifyEvent, _tx: &mut Tx| {
                let factor = (1.0 + e.delta).clamp(theme::glyph::MIN_SCALE, theme::glyph::MAX_SCALE);
                if factor != 1.0 {
                    actions.emit(OverlayAction::Zoom {
                        factor,
                        x: e.x,
                        y: e.y,
                    });
                }
                true
            }
        }));

    let glyph_model = GlyphLayerModel {
        lines: model.lines.clone(),
        selection: model.selection.clone(),
    };
    let glyph_opts = GlyphLayerOptions {
        points_per_px: pp,
        image_points: (iw, ih),
        camera: layout.camera,
        zoom_mode: layout.zoom_mode,
        image: resources.image.clone(),
        diff_image: resources.diff_image.clone(),
        diff: model.diff,
        fit_mode: layout.fit_mode,
        show_boxes: layout.show_boxes,
        pan_threshold,
        image_opacity: layout
            .screenshot_alpha
            .unwrap_or(model.overlay_screenshot_alpha),
        drag_tracker: layout.drag_tracker.clone(),
    };
    root = root.child(glyph::glyph_layer(
        &glyph_model,
        theme,
        &glyph_opts,
        actions,
    ));

    // Back / close control above glyphs (capture/share chrome).
    if model.show_back {
        let sink = actions.clone();
        root = root.child(
            el()
                .key("overlay-back")
                .role("button")
                .label("Close overlay")
                .absolute(12.0 + safe[3].max(0.0), top + 6.0)
                .size(40.0, 40.0)
                .radius(20.0)
                .fill(theme.card)
                .center()
                .on_press(TxHandler::any(move |_tx: &mut Tx| {
                    sink.emit(OverlayAction::TapAway)
                }))
                .child(
                    text("←")
                        .font(TextStyle::new(20.0, 500.0))
                        .color(theme.text),
                ),
        );
    }

    // Diff toggle (only when the setting enables it).
    if model.show_diff {
        let sink = actions.clone();
        let active = model.diff;
        root = root.child(
            el()
                .key("overlay-diff")
                .role("button")
                .label("Toggle OCR diff view")
                .pin(None, Some(top + 6.0), Some(12.0 + safe[1].max(0.0)), None)
                .size(58.0, 40.0)
                .radius(20.0)
                .fill(if active {
                    theme.indicator
                } else {
                    theme.card
                })
                .center()
                .on_press(TxHandler::any(move |_tx: &mut Tx| {
                    sink.emit(OverlayAction::ToggleDiff)
                }))
                .child(
                    text("Diff")
                        .font(TextStyle::new(13.0, 600.0))
                        .color(if active {
                            rune::Color::WHITE
                        } else {
                            theme.text
                        }),
                ),
        );
    }

    // Status chip (+ progress bar when determinate, or an indeterminate bar
    // while loading with no numeric fraction).
    let indeterminate = model.loading && model.progress_fraction().is_none();
    if !model.status.is_empty() || model.progress_fraction().is_some() || indeterminate {
        let status_y = status_chip_y(ih, top, bottom, panel_open, panel_top, at_top);
        let mut stack = rune::col().items_center().gap(4.0);
        if !model.status.is_empty() {
            stack = stack.child(
                text(model.status.clone())
                    .font(theme::typography::SECTION)
                    .color(theme.text)
                    .padding(6.0)
                    .fill(theme.card)
                    .radius(theme::radius::TOAST)
                    .wrap(),
            );
        }
        if let Some(p) = model.progress_fraction() {
            stack = stack.child(
                rune::col()
                    .w(140.0)
                    .padding(6.0)
                    .fill(theme.card)
                    .radius(theme::radius::TOAST)
                    .child(widgets::progress_bar(
                        None,
                        p,
                        theme,
                        theme::app_accent(0, true),
                    )),
            );
        } else if indeterminate {
            stack = stack.child(
                rune::col()
                    .w(140.0)
                    .padding(6.0)
                    .fill(theme.card)
                    .radius(theme::radius::TOAST)
                    .child(widgets::progress_bar(
                        None,
                        0.35,
                        theme,
                        theme::app_accent(0, true),
                    )),
            );
        }
        root = root.child(
            row()
                .key("overlay-status")
                .absolute(0.0, status_y)
                .w_full()
                .justify_center()
                .child(stack),
        );
    }

    // Active panel.
    if panel_open {
        match model.panel {
            Some(PanelKind::Lookup) => {
                let mut lookup = model.lookup.clone().unwrap_or_else(|| {
                    let (line, char) = model.panel_anchor().unwrap_or((0, 0));
                    LookupPanelModel {
                        line,
                        char,
                        loading: model.loading,
                        ..Default::default()
                    }
                });
                lookup.show_bookmark = layout.show_bookmark;
                root = root.child(lookup_panel(&lookup, theme, &placement, actions));
            }
            Some(PanelKind::Alternatives) => {
                if let Some(mut alt) = model.alternatives.clone() {
                    alt.allow_manual = layout.allow_manual && alt.allow_manual;
                    if alt.fallback_glyph.is_none() {
                        alt.fallback_glyph = model.glyph_char_at(alt.line, alt.char);
                    }
                    if let Some(preview) = &resources.preview {
                        alt.preview = Some(preview.clone());
                    }
                    root = root.child(alternatives::alternatives_panel(
                        &alt,
                        theme,
                        &placement,
                        manual,
                        actions,
                    ));
                }
            }
            None => {}
        }

        // Neighbours strip/column beside the open panel.
        if let Some(neighbors) = &model.neighbors {
            let nlayout = match layout.sheet_style {
                SheetStyle::BottomSheet => NeighborsLayout {
                    orientation: Orientation::Horizontal,
                    is_landscape: false,
                    top_pin: if at_top {
                        Some(panel_bottom + theme::sheet::CHIP_GAP)
                    } else {
                        None
                    },
                    bottom_pin: if at_top {
                        None
                    } else {
                        Some(sheet_h + bottom + theme::sheet::CHIP_GAP)
                    },
                    left_pin: Some(theme::chips::STRIP_INSET),
                    right_pin: Some(theme::chips::STRIP_INSET),
                    viewport_w: (iw - 16.0).max(1.0),
                    width: theme::sheet::NEIGHBOR_COLUMN_WIDTH,
                    viewport_h: layout.viewport.1,
                    long_press_copy: layout.long_press_copy,
                },
                SheetStyle::SideColumn { right } => {
                    let width = layout.side_column_width * layout.ui_scale.max(0.1);
                    let nwidth = theme::sheet::NEIGHBOR_COLUMN_WIDTH * layout.ui_scale.max(0.1);
                    // The neighbour column sits directly inside the panel:
                    // panel right -> neighbour pinned `width` from the right;
                    // panel left -> neighbour pinned `width` from the left.
                    NeighborsLayout {
                        orientation: Orientation::Vertical,
                        is_landscape: layout.viewport.0 > layout.viewport.1,
                        top_pin: Some(0.0),
                        bottom_pin: Some(0.0),
                        left_pin: if right { None } else { Some(width) },
                        right_pin: if right { Some(width) } else { None },
                        viewport_w: layout.viewport.0,
                        width: nwidth,
                        viewport_h: layout.viewport.1,
                        long_press_copy: layout.long_press_copy,
                    }
                }
            };
            root = root.child(neighbors_strip(neighbors, theme, &nlayout, actions));
        }
    }

    // Toast above the sheet.
    if let Some(toast) = &model.toast {
        let ty = toast_y(ih, top, bottom, panel_top, at_top);
        root = root.child(
            row()
                .key("overlay-toast")
                .absolute(0.0, ty)
                .w_full()
                .justify_center()
                .child(widgets::toast(toast, theme)),
        );
    }

    root
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::ActionQueue;
    use crate::alternatives::CandidateModel;
    use crate::entry::UiEntry;
    use crate::neighbors::NeighborLineModel;

    fn sample_overlay() -> OverlayModel {
        let mut line = GlyphLine::default();
        line.index = 0;
        line.text = "あ".into();
        line.chars = vec!["あ".into()];
        line.boxes = vec![[0.0, 0.0, 40.0, 40.0]];
        OverlayModel {
            status: "1 ln | 1 chr | 12ms".into(),
            progress: 0.5,
            loading: false,
            density: 2.0,
            image_width: 400,
            image_height: 800,
            lines: vec![line],
            selection: Some(GlyphSelection::new(0, 0, 1)),
            lookup: Some(LookupPanelModel {
                line: 0,
                char: 0,
                word: "あ".into(),
                entries: vec![UiEntry {
                    term: "あ".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            alternatives: Some(AlternativesModel {
                line: 0,
                char: 0,
                manual: true,
                candidates: vec![CandidateModel {
                    ch: "あ".into(),
                    selected: true,
                    source: "head".into(),
                }],
                ..Default::default()
            }),
            neighbors: Some(NeighborsModel {
                lines: vec![NeighborLineModel {
                    line: 0,
                    chars: vec!["あ".into()],
                }],
                selected_line: 0,
                selected_char: 0,
            }),
            toast: Some("Copied".into()),
            panel: Some(PanelKind::Lookup),
            show_back: true,
            show_diff: true,
            diff: false,
            ..Default::default()
        }
    }

    #[test]
    fn overlay_model_serde_round_trip_and_mobile_keys() {
        let model = sample_overlay();
        let json = serde_json::to_string(&model).unwrap();
        let back: OverlayModel = serde_json::from_str(&json).unwrap();
        assert_eq!(back.status, model.status);
        assert_eq!(back.panel, Some(PanelKind::Lookup));
        assert_eq!(back.image_width, 400);
        assert_eq!(back.progress_fraction(), Some(0.5));
        assert!(json.contains("\"statusBarHeight\""));
        assert!(json.contains("\"showBack\""));
        assert!(json.contains("\"panel\":\"lookup\""));
        let negative = OverlayModel::default();
        assert_eq!(negative.progress_fraction(), None);
    }

    #[test]
    fn layout_helpers_match_mobile_rules() {
        assert_eq!(sheet_panel_height(1000.0), 420.0);
        assert_eq!(sheet_panel_height(200.0), 180.0);
        assert_eq!(sheet_panel_height(2000.0), 440.0);
        // Anchor near the bottom opens the sheet at the top.
        assert!(panel_opens_at_top(1000.0, 300.0, 0.0, Some(800.0), None));
        assert!(!panel_opens_at_top(1000.0, 300.0, 0.0, Some(100.0), None));
        assert!(!panel_opens_at_top(1000.0, 300.0, 0.0, None, None));
        let lines = vec![{
            let mut l = GlyphLine::default();
            l.boxes = vec![[0.0, 100.0, 20.0, 140.0]];
            l
        }];
        assert_eq!(char_center_y(&lines, 0, 0, 1.0), Some(120.0));
    }

    struct OverlayState {
        model: OverlayModel,
        layout: OverlayLayout,
        resources: OverlayResources,
        theme: Theme,
        actions: ActionSink<OverlayAction>,
    }

    fn overlay_surface(s: &OverlayState, _cx: &mut rune::Cx<OverlayState>) -> El {
        overlay_view(
            &s.model,
            &s.layout,
            &s.resources,
            None,
            &s.theme,
            &s.actions,
        )
    }

    #[test]
    fn overlay_composes_panel_neighbors_status_toast_and_chrome() {
        let (sink, queue): (ActionSink<OverlayAction>, ActionQueue<OverlayAction>) =
            ActionSink::queue();
        let state = OverlayState {
            model: sample_overlay(),
            layout: OverlayLayout::default(),
            resources: OverlayResources::default(),
            theme: theme::overlay_theme(),
            actions: sink,
        };
        let mut rt = rune::Runtime::new(
            state,
            overlay_surface,
            (411.0, 914.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("overlay-root").is_some());
        assert!(rt.find("glyph-0-0").is_some());
        assert!(rt.find("dictionary-panel-0-0").is_some());
        assert!(rt.find("neighbor-strip").is_some());
        assert!(rt.find("overlay-status").is_some());
        assert!(rt.find("overlay-toast").is_some());
        assert!(rt.find("overlay-back").is_some());
        assert!(rt.find("overlay-diff").is_some());
        rt.click("overlay-diff");
        rt.click("overlay-back");
        rt.click("lookup-close");
        assert_eq!(
            queue.take(),
            vec![
                OverlayAction::ToggleDiff,
                OverlayAction::TapAway,
                OverlayAction::ClosePanel,
            ]
        );
    }

    #[test]
    fn neighbors_strip_can_be_touch_dragged() {
        let mut model = sample_overlay();
        model.neighbors = Some(NeighborsModel {
            lines: vec![NeighborLineModel {
                line: 0,
                chars: (0..40).map(|i| char::from_u32(0x3042 + (i % 40)).unwrap().to_string()).collect(),
            }],
            selected_line: 0,
            selected_char: 0,
        });
        let (sink, _queue): (ActionSink<OverlayAction>, ActionQueue<OverlayAction>) =
            ActionSink::queue();
        let state = OverlayState {
            model,
            layout: OverlayLayout::default(),
            resources: OverlayResources::default(),
            theme: theme::overlay_theme(),
            actions: sink,
        };
        let mut rt = rune::Runtime::new(
            state,
            overlay_surface,
            (411.0, 914.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        let (_strip_x, strip_y) = rt.find("neighbor-strip").expect("neighbor strip");
        let (x, y) = (200.0, strip_y);
        rt.touch(1, rune::TouchPhase::Started, x, y, 0.0);
        rt.frame(0.016);
        for (i, dx) in [20.0f32, 60.0, 120.0].into_iter().enumerate() {
            rt.touch(1, rune::TouchPhase::Moved, x - dx, y, 0.016 * (i as f64 + 1.0));
            rt.frame(0.016 * (i as f64 + 2.0));
        }
        rt.touch(1, rune::TouchPhase::Ended, x - 120.0, y, 0.1);
        rt.frame(0.2);
        let (ox, _) = rt.scroll_offset_f64("neighbor-strip").unwrap_or((0.0, 0.0));
        assert!(ox > 10.0, "neighbor strip did not scroll: offset {ox}");
    }

    #[test]
    fn neighbor_column_can_be_touch_dragged_in_landscape() {
        let mut model = sample_overlay();
        model.image_width = 1600;
        model.image_height = 800;
        model.neighbors = Some(NeighborsModel {
            lines: (0..20)
                .map(|l| NeighborLineModel {
                    line: l,
                    chars: (0..6)
                        .map(|i| char::from_u32((0x3042 + ((l * 6 + i) % 40)) as u32).unwrap().to_string())
                        .collect(),
                })
                .collect(),
            selected_line: 0,
            selected_char: 0,
        });
        let (sink, _queue): (ActionSink<OverlayAction>, ActionQueue<OverlayAction>) =
            ActionSink::queue();
        let state = OverlayState {
            model,
            layout: OverlayLayout {
                sheet_style: SheetStyle::SideColumn { right: true },
                viewport: (800.0, 400.0),
                side_column_width: 240.0,
                ..Default::default()
            },
            resources: OverlayResources::default(),
            theme: theme::overlay_theme(),
            actions: sink,
        };
        let mut rt = rune::Runtime::new(
            state,
            overlay_surface,
            (800.0, 400.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        let (cx, cy) = rt.find("neighbor-selected-0-0").expect("chip");
        rt.touch(1, rune::TouchPhase::Started, cx, cy, 0.0);
        rt.frame(0.016);
        for (i, dy) in [20.0f32, 60.0, 120.0].into_iter().enumerate() {
            rt.touch(1, rune::TouchPhase::Moved, cx, cy - dy, 0.016 * (i as f64 + 1.0));
            rt.frame(0.016 * (i as f64 + 2.0));
        }
        rt.touch(1, rune::TouchPhase::Ended, cx, cy - 120.0, 0.2);
        rt.frame(0.3);
        let (_, oy) = rt.scroll_offset_f64("neighbor-column").unwrap_or((0.0, 0.0));
        assert!(oy > 10.0, "neighbor column did not scroll: offset {oy}");
    }

    #[test]
    fn overlay_alternatives_panel_with_side_column_flow() {
        let mut model = sample_overlay();
        model.panel = Some(PanelKind::Alternatives);
        let (sink, _queue): (ActionSink<OverlayAction>, ActionQueue<OverlayAction>) =
            ActionSink::queue();
        let state = OverlayState {
            model,
            layout: OverlayLayout {
                sheet_style: SheetStyle::SideColumn { right: true },
                zoom_mode: ZoomMode::Relayout,
                input: InputKind::Pointer,
                viewport: (800.0, 600.0),
                ..Default::default()
            },
            resources: OverlayResources::default(),
            theme: theme::overlay_theme(),
            actions: sink,
        };
        let mut rt = rune::Runtime::new(
            state,
            overlay_surface,
            (800.0, 600.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("alternatives-panel-0-0").is_some());
        assert!(rt.find("neighbor-column").is_some());
    }
}
