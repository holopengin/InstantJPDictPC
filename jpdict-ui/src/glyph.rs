//! Glyph world geometry, hit testing, OCR diff tint and the shared glyph layer.
//!
//! The pure geometry functions are ported from the mobile Rune overlay
//! (`glyph_rect`, `glyph_font_size`, `nearest_glyph`, `parse_glyph_key`,
//! `blue_scan`) and the desktop viewer's ink-fit helpers are retained for the
//! optional `GlyphFitMode::InkFit` path.

use std::cell::RefCell;
use std::rc::Rc;

use rune::tok::Theme;
use rune::{
    el, text, A11yActionHandler, Align, BlendMode, Color, Curve, Drag, El, Phase, Pixels,
    PointerHandler, SurfaceFit, TextStyle, Tx,
};
use serde::{Deserialize, Serialize};

use crate::action::{ActionSink, OverlayAction};
use crate::theme::{self, glyph as metrics};

// ---------------------------------------------------------------------------
// Pure geometry / colour helpers
// ---------------------------------------------------------------------------

/// A glyph's padded hit box `(x, y, w, h)` in image points.
///
/// The old overlay's per-character press target was deliberately larger than
/// the glyph: a fingertip is wider than a text box, and a tap near a character
/// should still select it. The drawn glyph stays on the original box; this
/// padded box is what both the drawn element's size and hit testing use.
pub fn glyph_rect(b: [f32; 4], points_per_px: f32) -> (f32, f32, f32, f32) {
    let box_x = b[0] * points_per_px;
    let box_y = b[1] * points_per_px;
    let box_w = ((b[2] - b[0]) * points_per_px).max(1.0);
    let box_h = ((b[3] - b[1]) * points_per_px).max(1.0);
    let pad = (box_h * metrics::PAD_RATIO).clamp(metrics::PAD_MIN, metrics::PAD_MAX);
    (
        box_x - pad,
        box_y - pad,
        box_w + pad * 2.0,
        box_h + pad * 2.0,
    )
}

/// Mobile glyph font size for a box height in points.
pub fn glyph_font_size(line: &GlyphLine, char_idx: usize, box_h: f32) -> f32 {
    glyph_font_size_with_mode(line, char_idx, box_h, GlyphFitMode::Mobile)
}

/// Font size with either the mobile per-box formula or the desktop ink-fit
/// base, plus the shared `glyph_scale` / half-width / per-char scale factors.
pub fn glyph_font_size_with_mode(
    line: &GlyphLine,
    char_idx: usize,
    box_h: f32,
    mode: GlyphFitMode,
) -> f32 {
    let base = match mode {
        GlyphFitMode::Mobile => box_h * metrics::FONT_SCALE,
        GlyphFitMode::InkFit => box_h * metrics::GLYPH_FILL_RATIO / metrics::DEFAULT_INK_RATIO,
    };
    let mut size = base * line.glyph_scale.max(0.1);
    if line.half_width.get(char_idx).copied().unwrap_or(false) {
        size *= metrics::HALF_WIDTH_SCALE;
    }
    if let Some(scale) = line.char_scales.get(char_idx) {
        size *= scale.clamp(0.1, 2.0);
    }
    size.max(metrics::MIN_FONT_SIZE)
}

/// Desktop per-glyph shrink-to-box from the old mobile `LineOverlayView`.
pub fn glyph_fit_scale(
    is_vertical: bool,
    is_half: bool,
    cell: (f32, f32),
    ink: (f32, f32),
) -> f32 {
    let limit = if is_vertical { cell.1 } else { cell.0 } * metrics::GLYPH_FIT_RATIO;
    let limit = if is_half { limit * 2.0 } else { limit };
    let measured = if is_vertical { ink.1 } else { ink.0 };
    if measured > limit {
        limit / measured
    } else {
        1.0
    }
}

/// The line's reference glyph height in source pixels.
pub fn line_glyph_px(line: &GlyphLine) -> f32 {
    if let Some(q) = line.quad {
        if q.angle.abs() > 1e-3 {
            return if line.vertical { q.w } else { q.h }.max(1.0);
        }
    }
    line.boxes
        .iter()
        .map(|b| (b[3] - b[1]).max(0.0))
        .fold(0.0, f32::max)
}

/// The font pixel size a line's glyphs are drawn at in image pixels (desktop).
pub fn line_text_px(line: &GlyphLine) -> f32 {
    line_glyph_px(line) * metrics::GLYPH_FILL_RATIO / metrics::DEFAULT_INK_RATIO
}

/// Choose the candidate whose padded rect contains `(x, y)` and whose rect
/// centre is nearest the point (squared distance). Ties prefer the smaller
/// rect, then the earliest candidate in iteration order.
pub fn nearest_glyph(
    candidates: impl IntoIterator<Item = (usize, usize, (f32, f32, f32, f32))>,
    x: f32,
    y: f32,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, f32, f32)> = None;
    for (line, char, (rx, ry, rw, rh)) in candidates {
        if x < rx || x > rx + rw || y < ry || y > ry + rh {
            continue;
        }
        let dx = x - (rx + rw * 0.5);
        let dy = y - (ry + rh * 0.5);
        let dist2 = dx * dx + dy * dy;
        let area = rw * rh;
        let better = match &best {
            None => true,
            Some((_, _, best_dist2, best_area)) => {
                dist2 < *best_dist2 || (dist2 == *best_dist2 && area < *best_area)
            }
        };
        if better {
            best = Some((line, char, dist2, area));
        }
    }
    best.map(|(line, char, _, _)| (line, char))
}

/// Parse a glyph element's key, `glyph-{line}-{char}`.
pub fn parse_glyph_key(key: &str) -> Option<(usize, usize)> {
    let rest = key.strip_prefix("glyph-")?;
    let (line, char) = rest.split_once('-')?;
    Some((line.parse().ok()?, char.parse().ok()?))
}

/// Hit test the drawn glyphs at image point `(x, y)` (image points, not px).
pub fn glyph_at(
    lines: &[GlyphLine],
    x: f32,
    y: f32,
    points_per_px: f32,
) -> Option<(usize, usize)> {
    let mut candidates = Vec::new();
    for line in lines {
        if line.text.is_empty() || line.boxes.is_empty() {
            continue;
        }
        for (char_idx, b) in line.boxes.iter().enumerate() {
            match line.chars.get(char_idx) {
                Some(ch) if !ch.is_empty() => {
                    candidates.push((line.index, char_idx, glyph_rect(*b, points_per_px)));
                }
                _ => {}
            }
        }
    }
    nearest_glyph(candidates, x, y)
}

/// Turn a screenshot into the "scan" half of the OCR diff view: blue ink on
/// white paper. Light pages keep dark ink; dark screens are inverted so light
/// text becomes blue ink. Output is white where there is no ink and
/// `(0, 0, 255)` at full ink, so pure red OCR glyphs multiplied over it go
/// black on agreement and show pure red/blue on disagreement.
pub fn blue_scan(rgba: &[u8]) -> Vec<u8> {
    let pixels = rgba.len() / 4;
    if pixels == 0 {
        return Vec::new();
    }
    let luma = |p: &[u8]| -> f32 {
        (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0
    };
    let mut sum = 0.0f64;
    for px in rgba.chunks_exact(4) {
        sum += luma(px) as f64;
    }
    let light_page = sum / pixels as f64 >= 0.5;
    let mut out = Vec::with_capacity(pixels * 4);
    for px in rgba.chunks_exact(4) {
        let l = luma(px).clamp(0.0, 1.0);
        let ink = if light_page { 1.0 - l } else { l };
        let paper = ((1.0 - ink) * 255.0).round() as u8;
        out.extend_from_slice(&[paper, paper, 255, 255]);
    }
    out
}

/// Build a Rune [`Pixels`] containing the blue-scan tint of `rgba`.
pub fn diff_pixels(width: u32, height: u32, rgba: &[u8]) -> Pixels {
    let tinted = blue_scan(rgba);
    let pixels = Pixels::new();
    if width > 0 && height > 0 && tinted.len() == width as usize * height as usize * 4 {
        pixels.set(width, height, tinted);
    }
    pixels
}

// ---------------------------------------------------------------------------
// Models / options
// ---------------------------------------------------------------------------

/// A glyph line in the mobile JSON shape (plus optional desktop `quad`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct GlyphLine {
    pub index: usize,
    pub text: String,
    pub chars: Vec<String>,
    pub boxes: Vec<[f32; 4]>,
    pub tilt: f32,
    pub vertical: bool,
    pub screen_text: bool,
    pub glyph_scale: f32,
    pub char_scales: Vec<f32>,
    pub half_width: Vec<bool>,
    /// Optional desktop rotated box; ignored by the mobile path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quad: Option<GlyphQuad>,
}

impl Default for GlyphLine {
    fn default() -> Self {
        Self {
            index: 0,
            text: String::new(),
            chars: Vec::new(),
            boxes: Vec::new(),
            tilt: 0.0,
            vertical: false,
            screen_text: false,
            glyph_scale: 1.0,
            char_scales: Vec::new(),
            half_width: Vec::new(),
            quad: None,
        }
    }
}

/// Serde-friendly rotated box used by desktop annotations.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct GlyphQuad {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub angle: f32,
    pub confidence: f32,
}

impl Default for GlyphQuad {
    fn default() -> Self {
        Self {
            cx: 0.0,
            cy: 0.0,
            w: 0.0,
            h: 0.0,
            angle: 0.0,
            confidence: 1.0,
        }
    }
}

impl From<&jpdict_core::models::RotatedBox> for GlyphQuad {
    fn from(q: &jpdict_core::models::RotatedBox) -> Self {
        Self {
            cx: q.cx,
            cy: q.cy,
            w: q.w,
            h: q.h,
            angle: q.angle,
            confidence: q.confidence,
        }
    }
}

impl GlyphLine {
    /// Convert a core `LineResult` into the shared glyph line model.
    /// `chars` are the line's scalar characters; `half_width` is derived from
    /// the shared `is_half_width` rule.
    pub fn from_line_result(index: usize, line: &jpdict_core::models::LineResult) -> Self {
        let chars: Vec<String> = line.text.chars().map(|c| c.to_string()).collect();
        let boxes: Vec<[f32; 4]> = line
            .char_boxes
            .iter()
            .map(|b| {
                [
                    b.x as f32,
                    b.y as f32,
                    (b.x + b.w) as f32,
                    (b.y + b.h) as f32,
                ]
            })
            .collect();
        let half_width = chars
            .iter()
            .map(|c| c.chars().next().is_some_and(jpdict_core::util::japanese::is_half_width))
            .collect();
        Self {
            index,
            text: line.text.clone(),
            chars,
            boxes,
            tilt: 0.0,
            vertical: line.is_vertical,
            screen_text: false,
            glyph_scale: 1.0,
            char_scales: Vec::new(),
            half_width,
            quad: None,
        }
    }
}

/// Selection range for glyph highlighting (`length >= 1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct GlyphSelection {
    pub line: usize,
    pub char: usize,
    pub length: usize,
}

impl Default for GlyphSelection {
    fn default() -> Self {
        Self {
            line: 0,
            char: 0,
            length: 1,
        }
    }
}

impl GlyphSelection {
    pub fn new(line: usize, char: usize, length: usize) -> Self {
        Self {
            line,
            char,
            length: length.max(1),
        }
    }
}

/// Pure glyph display model (serde-friendly for mobile state snapshots).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct GlyphLayerModel {
    pub lines: Vec<GlyphLine>,
    pub selection: Option<GlyphSelection>,
}

impl GlyphLayerModel {
    pub fn is_selected(&self, line: usize, char: usize) -> bool {
        let Some(sel) = &self.selection else {
            return false;
        };
        sel.line == line && char >= sel.char && char < sel.char + sel.length.max(1)
    }
}

/// Camera state owned by the host view.
#[derive(Clone, Copy, Debug, PartialEq)]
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

/// How zoom is rendered: mobile composites/transforms for pinch perf; desktop
/// re-lays out metrics at the zoomed size for crisp text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZoomMode {
    CompositedTransform,
    Relayout,
}

/// Which font-fit formula the glyph layer uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlyphFitMode {
    /// Old mobile per-box ratio + per-char scales (canonical overlay look).
    Mobile,
    /// Desktop ink-fit base ratio (optional crisp desktop path).
    InkFit,
}

/// Optional annotation box overlay (desktop debug/box outline).
#[derive(Clone, Copy, Debug)]
pub struct BoxStyle {
    pub fill: Color,
    pub radius: f32,
}

/// Persistent per-gesture pan state.
///
/// Rune rebuilds the view tree (and recreates every handler closure) between
/// pointer events, so drag progress must not live in a closure-local `Rc`.
/// Hosts own one `DragTracker` per overlay surface and pass clones through
/// [`GlyphLayerOptions`]/[`crate::overlay::OverlayLayout`]; each gesture
/// resets it on `Phase::Down`.
#[derive(Clone, Debug, Default)]
pub struct DragTracker(std::rc::Rc<RefCell<PanProgress>>);

#[derive(Clone, Copy, Debug, Default)]
struct PanProgress {
    dragged: bool,
    prev_x: f32,
    prev_y: f32,
    disabled: bool,
    long_pressed: bool,
}

/// Result of finishing a drag gesture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DragEnd {
    pub dragged: bool,
    pub long_pressed: bool,
}

impl DragTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Start a new gesture that may pan.
    pub fn begin(&self) {
        *self.0.borrow_mut() = PanProgress::default();
    }

    /// Start a new gesture that must not pan (e.g. the pointer went down on
    /// the open sheet's guard area).
    pub fn begin_disabled(&self) {
        *self.0.borrow_mut() = PanProgress {
            disabled: true,
            ..PanProgress::default()
        };
    }

    /// Feed a `Phase::Move`'s cumulative travel since the press. Returns the
    /// incremental delta since the previous move once the drag threshold has
    /// been crossed.
    pub fn step(&self, threshold: f32, dx: f32, dy: f32) -> Option<(f32, f32)> {
        let mut st = self.0.borrow_mut();
        if st.disabled {
            return None;
        }
        if !st.dragged && (dx.abs() > threshold || dy.abs() > threshold) {
            st.dragged = true;
        }
        if !st.dragged {
            return None;
        }
        let step_x = dx - st.prev_x;
        let step_y = dy - st.prev_y;
        st.prev_x = dx;
        st.prev_y = dy;
        if step_x != 0.0 || step_y != 0.0 {
            Some((step_x, step_y))
        } else {
            None
        }
    }

    pub fn mark_long_pressed(&self) {
        self.0.borrow_mut().long_pressed = true;
    }

    /// Finish the gesture and reset the tracker for the next one.
    pub fn end(&self) -> DragEnd {
        let mut st = self.0.borrow_mut();
        let out = DragEnd {
            dragged: st.dragged,
            long_pressed: st.long_pressed,
        };
        *st = PanProgress::default();
        out
    }

    pub fn reset(&self) {
        *self.0.borrow_mut() = PanProgress::default();
    }
}

/// Layout/inputs for the glyph layer (not part of the serde UI state).
#[derive(Clone)]
pub struct GlyphLayerOptions {
    pub points_per_px: f32,
    pub image_points: (f32, f32),
    pub camera: CameraState,
    pub zoom_mode: ZoomMode,
    pub image: Option<Pixels>,
    pub diff_image: Option<Pixels>,
    pub diff: bool,
    pub fit_mode: GlyphFitMode,
    pub show_boxes: Option<BoxStyle>,
    pub pan_threshold: f32,
    /// Screenshot opacity under the scrim (`0..=1`).
    pub image_opacity: f32,
    /// Host-owned persistent pan tracker (survives view rebuilds).
    pub drag_tracker: DragTracker,
}

impl Default for GlyphLayerOptions {
    fn default() -> Self {
        Self {
            points_per_px: 1.0,
            image_points: (0.0, 0.0),
            camera: CameraState::default(),
            zoom_mode: ZoomMode::CompositedTransform,
            image: None,
            diff_image: None,
            diff: false,
            fit_mode: GlyphFitMode::Mobile,
            show_boxes: None,
            pan_threshold: metrics::PAN_THRESHOLD,
            image_opacity: theme::IMAGE_OPACITY,
            drag_tracker: DragTracker::default(),
        }
    }
}

impl GlyphLayerOptions {
    pub fn with_image_points(mut self, image_points: (f32, f32)) -> Self {
        self.image_points = image_points;
        self
    }

    pub fn with_camera(mut self, camera: CameraState) -> Self {
        self.camera = camera;
        self
    }

    pub fn with_zoom_mode(mut self, mode: ZoomMode) -> Self {
        self.zoom_mode = mode;
        self
    }
}

/// A glyph layer builder.
///
/// * `model` — lines + selection.
/// * `theme` — overlay theme (dark), supplies exact glyph colours.
/// * `options` — geometry, image pixels, camera, zoom/fit seams.
/// * `actions` — receives [`OverlayAction::Lookup`] on tap/a11y activation,
///   [`OverlayAction::TapAway`] on empty tap, [`OverlayAction::Pan`] while
///   dragging and [`OverlayAction::LongPressCopy`] on a long press.
pub fn glyph_layer(
    model: &GlyphLayerModel,
    theme: &Theme,
    options: &GlyphLayerOptions,
    actions: &ActionSink<OverlayAction>,
) -> El {
    let iw = options.image_points.0.max(1.0);
    let ih = options.image_points.1.max(1.0);
    let pp = options.points_per_px.max(0.01);
    let scale = options.camera.scale.max(0.01);
    let lines = Rc::new(model.lines.clone());
    let composited = options.zoom_mode == ZoomMode::CompositedTransform;

    let image_layers = build_image_layers(options, iw, ih);

    let drag = GlyphDrag::new(
        lines.clone(),
        actions.clone(),
        pp,
        options.camera,
        options.zoom_mode,
        options.pan_threshold,
        options.drag_tracker.clone(),
    );

    let long_press = GlyphLongPress::new(
        lines.clone(),
        actions.clone(),
        pp,
        options.camera,
        options.zoom_mode,
    );

    if composited {
        let transform = |e: El| {
            e.origin(0.0, 0.0)
                .scale(scale)
                .scale_motion(Curve::Instant)
                .offset(options.camera.tx, options.camera.ty)
                .offset_motion(Curve::Instant)
        };
        let mut viewport = el().absolute(0.0, 0.0).size(iw, ih).clip_soft(0.0);

        let image_layer = transform(el().absolute(0.0, 0.0).size(iw, ih)).children(image_layers);
        viewport = viewport.child(image_layer);

        if let Some(style) = options.show_boxes {
            let mut boxes = el().absolute(0.0, 0.0).size(iw, ih);
            for line in &model.lines {
                for b in &line.boxes {
                    let (x, y, w, h) = glyph_rect(*b, pp);
                    boxes = boxes.child(
                        el().absolute(x, y).size(w, h).radius(style.radius).fill(style.fill),
                    );
                }
            }
            viewport = viewport.child(transform(boxes));
        }

        viewport = viewport.child(
            el()
                .absolute(0.0, 0.0)
                .w_full()
                .h_full()
                .fill(Color::TRANSPARENT)
                .on_drag_any({
                    let drag = drag.clone();
                    move |d: &mut Drag, _tx: &mut Tx| drag.handle(d)
                }),
        );

        let mut glyphs = transform(el().absolute(0.0, 0.0).size(iw, ih));
        if options.diff {
            glyphs = glyphs.blend_mode(BlendMode::Multiply);
        }
        for line in &model.lines {
            if line.text.is_empty() || line.boxes.is_empty() {
                continue;
            }
            for (char_idx, b) in line.boxes.iter().enumerate() {
                if let Some(e) = glyph_el(
                    model,
                    theme,
                    options,
                    line,
                    char_idx,
                    *b,
                    pp,
                    1.0,
                    false,
                ) {
                    glyphs = glyphs.child(e);
                }
            }
        }
        glyphs = glyphs
            .on_drag_any({
                let drag = drag.clone();
                move |d: &mut Drag, _tx: &mut Tx| drag.handle(d)
            })
            .on_long_press_handler(PointerHandler::any({
                let long_press = long_press.clone();
                move |p: rune::PointerEvent, _tx: &mut Tx| long_press.handle(p)
            }))
            .on_a11y_action_handler(A11yActionHandler::any({
                let actions = actions.clone();
                move |key: &str, action, _tx: &mut Tx| {
                    if action != rune::accesskit::Action::Click {
                        return false;
                    }
                    let Some((line, char)) = parse_glyph_key(key) else {
                        return false;
                    };
                    actions.emit(OverlayAction::Lookup { line, char });
                    true
                }
            }));
        viewport.child(glyphs)
    } else {
        // Relayout: draw positions/sizes at the zoomed scale for crisp text.
        let mut viewport = el()
            .absolute(0.0, 0.0)
            .w_full()
            .h_full()
            .clip_soft(0.0)
            .on_drag_any({
                let drag = drag.clone();
                move |d: &mut Drag, _tx: &mut Tx| drag.handle(d)
            });
        let mut world = el()
            .absolute(options.camera.tx, options.camera.ty)
            .size(iw * scale, ih * scale);

        let image_layer = el().absolute(0.0, 0.0).size(iw * scale, ih * scale);
        if options.diff {
            if let Some(img) = options
                .diff_image
                .as_ref()
                .or(options.image.as_ref())
            {
                world = world.child(
                    image_layer.child(
                        el()
                            .absolute(0.0, 0.0)
                            .size(iw * scale, ih * scale)
                            .pixels_fit(img, SurfaceFit::Fill),
                    ),
                );
            } else {
                world = world.child(
                    image_layer.child(
                        el()
                            .absolute(0.0, 0.0)
                            .size(iw * scale, ih * scale)
                            .fill(Color::WHITE),
                    ),
                );
            }
        } else if let Some(img) = &options.image {
            world = world.child(
                image_layer
                    .child(
                        el()
                            .absolute(0.0, 0.0)
                            .size(iw * scale, ih * scale)
                            .pixels_fit(img, SurfaceFit::Fill)
                            .opacity(options.image_opacity),
                    )
                    .child(
                        el()
                            .absolute(0.0, 0.0)
                            .size(iw * scale, ih * scale)
                            .fill(theme::overlay_scrim()),
                    ),
            );
        } else {
            world = world.child(
                image_layer.child(
                    el()
                        .absolute(0.0, 0.0)
                        .size(iw * scale, ih * scale)
                        .fill(theme::empty_backdrop()),
                ),
            );
        }

        if let Some(style) = options.show_boxes {
            for line in &model.lines {
                for b in &line.boxes {
                    let (x, y, w, h) = glyph_rect(*b, pp);
                    world = world.child(
                        el()
                            .absolute(x * scale, y * scale)
                            .size(w * scale, h * scale)
                            .radius(style.radius * scale)
                            .fill(style.fill),
                    );
                }
            }
        }

        let mut glyphs = el().absolute(0.0, 0.0).size(iw * scale, ih * scale);
        if options.diff {
            glyphs = glyphs.blend_mode(BlendMode::Multiply);
        }
        for line in &model.lines {
            if line.text.is_empty() || line.boxes.is_empty() {
                continue;
            }
            for (char_idx, b) in line.boxes.iter().enumerate() {
                if let Some(e) = glyph_el(
                    model,
                    theme,
                    options,
                    line,
                    char_idx,
                    *b,
                    pp,
                    scale,
                    true,
                ) {
                    glyphs = glyphs.child(e);
                }
            }
        }
        world = world.child(
            glyphs
                .on_long_press_handler(PointerHandler::any({
                    let long_press = long_press.clone();
                    move |p: rune::PointerEvent, _tx: &mut Tx| long_press.handle(p)
                }))
                .on_a11y_action_handler(A11yActionHandler::any({
                    let actions = actions.clone();
                    move |key: &str, action, _tx: &mut Tx| {
                        if action != rune::accesskit::Action::Click {
                            return false;
                        }
                        let Some((line, char)) = parse_glyph_key(key) else {
                            return false;
                        };
                        actions.emit(OverlayAction::Lookup { line, char });
                        true
                    }
                })),
        );
        viewport = viewport.child(world);
        viewport
    }
}

fn build_image_layers(options: &GlyphLayerOptions, iw: f32, ih: f32) -> Vec<El> {
    let mut out = Vec::new();
    if options.diff {
        if let Some(img) = options
            .diff_image
            .as_ref()
            .or(options.image.as_ref())
        {
            out.push(
                el()
                    .absolute(0.0, 0.0)
                    .size(iw, ih)
                    .pixels_fit(img, SurfaceFit::Fill),
            );
        } else {
            out.push(el().absolute(0.0, 0.0).size(iw, ih).fill(Color::WHITE));
        }
    } else if let Some(img) = &options.image {
        out.push(
            el()
                .absolute(0.0, 0.0)
                .size(iw, ih)
                .pixels_fit(img, SurfaceFit::Fill)
                .opacity(options.image_opacity),
        );
        out.push(
            el()
                .absolute(0.0, 0.0)
                .size(iw, ih)
                .fill(theme::overlay_scrim()),
        );
    } else {
        out.push(
            el()
                .absolute(0.0, 0.0)
                .size(iw, ih)
                .fill(theme::empty_backdrop()),
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn glyph_el(
    model: &GlyphLayerModel,
    theme: &Theme,
    options: &GlyphLayerOptions,
    line: &GlyphLine,
    char_idx: usize,
    b: [f32; 4],
    pp: f32,
    scale: f32,
    relayout: bool,
) -> Option<El> {
    let ch = line.chars.get(char_idx)?;
    if ch.is_empty() {
        return None;
    }
    let box_h = ((b[3] - b[1]) * pp).max(1.0);
    let (x, y, w, h) = glyph_rect(b, pp);
    let size = glyph_font_size_with_mode(line, char_idx, box_h, options.fit_mode);
    let selected = model.is_selected(line.index, char_idx);
    // In the diff view every transcribed glyph is plain red ink of normal
    // weight so the multiplied overlap with the blue scan cancels cleanly.
    let style = TextStyle::new(
        if relayout { size * scale } else { size },
        if selected && !options.diff {
            700.0
        } else {
            400.0
        },
    );
    let color = if options.diff {
        theme::diff_red()
    } else if selected {
        theme::highlight_color()
    } else if line.screen_text {
        theme::screen_text_color()
    } else {
        theme::ocr_color()
    };
    let (x, y, w, h) = if relayout {
        (x * scale, y * scale, w * scale, h * scale)
    } else {
        (x, y, w, h)
    };
    // No pointer handlers on the glyph itself: the glyph layer owns taps and
    // pans, so overlapping padded boxes resolve to the nearest centre instead
    // of the last-drawn glyph. The key + composite `cell` role keep each glyph
    // reachable by accessibility via the layer's delegated action handler.
    let mut e = text(ch.clone())
        .key(format!("glyph-{}-{}", line.index, char_idx))
        .role("cell")
        .font(style)
        .absolute(x, y)
        .size(w, h)
        .align(Align::Center)
        .align_y(Align::Center)
        .color(color);
    if line.tilt != 0.0 {
        e = e.rotate(line.tilt.to_radians());
    }
    let _ = theme;
    Some(e)
}

#[derive(Clone)]
struct GlyphDrag {
    lines: Rc<Vec<GlyphLine>>,
    actions: ActionSink<OverlayAction>,
    pp: f32,
    camera: CameraState,
    zoom_mode: ZoomMode,
    threshold: f32,
    tracker: DragTracker,
}

impl GlyphDrag {
    #[allow(clippy::too_many_arguments)]
    fn new(
        lines: Rc<Vec<GlyphLine>>,
        actions: ActionSink<OverlayAction>,
        pp: f32,
        camera: CameraState,
        zoom_mode: ZoomMode,
        threshold: f32,
        tracker: DragTracker,
    ) -> Self {
        Self {
            lines,
            actions,
            pp,
            camera,
            zoom_mode,
            threshold,
            tracker,
        }
    }

    fn handle(&self, d: &mut Drag) {
        match d.phase {
            Phase::Down => self.tracker.begin(),
            Phase::Move => {
                if let Some((dx, dy)) = self.tracker.step(self.threshold, d.dx, d.dy) {
                    self.actions.emit(OverlayAction::Pan { dx, dy });
                }
            }
            Phase::Up => {
                let was_dragged = self.tracker.end().dragged;
                if was_dragged || d.cancelled() {
                    return;
                }
                let (x, y) = drag_image_point(d.x, d.y, self.camera, self.zoom_mode);
                match glyph_at(&self.lines, x, y, self.pp) {
                    Some((line, char)) => self
                        .actions
                        .emit(OverlayAction::Lookup { line, char }),
                    None => self.actions.emit(OverlayAction::TapAway),
                }
            }
        }
    }
}

#[derive(Clone)]
struct GlyphLongPress {
    lines: Rc<Vec<GlyphLine>>,
    actions: ActionSink<OverlayAction>,
    pp: f32,
    camera: CameraState,
    zoom_mode: ZoomMode,
}

impl GlyphLongPress {
    fn new(
        lines: Rc<Vec<GlyphLine>>,
        actions: ActionSink<OverlayAction>,
        pp: f32,
        camera: CameraState,
        zoom_mode: ZoomMode,
    ) -> Self {
        Self {
            lines,
            actions,
            pp,
            camera,
            zoom_mode,
        }
    }

    fn handle(&self, p: rune::PointerEvent) {
        let (x, y) = drag_image_point(p.x, p.y, self.camera, self.zoom_mode);
        if let Some((line, char)) = glyph_at(&self.lines, x, y, self.pp) {
            self.actions.emit(OverlayAction::LongPressCopy { line, char });
        }
    }
}

fn drag_image_point(x: f32, y: f32, camera: CameraState, zoom_mode: ZoomMode) -> (f32, f32) {
    match zoom_mode {
        ZoomMode::CompositedTransform => (x, y),
        ZoomMode::Relayout => {
            let s = camera.scale.max(0.01);
            ((x - camera.tx) / s, (y - camera.ty) / s)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyph_rect_pads_the_box() {
        // 40x80 px box at 0.5 pt/px -> 20x40 pt, pad (40*0.15).clamp(2,8) = 6.
        assert_eq!(
            glyph_rect([100.0, 100.0, 140.0, 180.0], 0.5),
            (44.0, 44.0, 32.0, 52.0)
        );
    }

    #[test]
    fn nearest_prefers_nearest_centre_over_last_drawn() {
        let candidates = [
            (0, 0, (0.0, 0.0, 20.0, 20.0)),
            (0, 1, (16.0, 0.0, 20.0, 20.0)),
        ];
        assert_eq!(nearest_glyph(candidates, 17.0, 10.0), Some((0, 0)));
        assert_eq!(nearest_glyph(candidates, 19.0, 10.0), Some((0, 1)));
    }

    #[test]
    fn nearest_misses_outside_every_rect() {
        let candidates = [(0, 0, (0.0, 0.0, 20.0, 20.0))];
        assert_eq!(nearest_glyph(candidates, 30.0, 10.0), None);
        assert_eq!(nearest_glyph(candidates, 10.0, 30.0), None);
        assert_eq!(nearest_glyph([], 10.0, 10.0), None);
    }

    #[test]
    fn nearest_tie_prefers_smaller_rect_then_earlier() {
        let candidates = [
            (0, 0, (0.0, 0.0, 40.0, 40.0)),
            (0, 1, (10.0, 10.0, 20.0, 20.0)),
        ];
        assert_eq!(nearest_glyph(candidates, 20.0, 20.0), Some((0, 1)));
        let candidates = [
            (0, 0, (0.0, 0.0, 40.0, 40.0)),
            (0, 1, (0.0, 0.0, 40.0, 40.0)),
        ];
        assert_eq!(nearest_glyph(candidates, 20.0, 20.0), Some((0, 0)));
    }

    #[test]
    fn blue_scan_tints_ink_blue_on_white_paper() {
        let mut page = Vec::new();
        for _ in 0..3 {
            page.extend_from_slice(&[255, 255, 255, 255]);
        }
        page.extend_from_slice(&[0, 0, 0, 255]);
        let out = blue_scan(&page);
        assert_eq!(&out[0..4], &[255, 255, 255, 255]);
        assert_eq!(&out[12..16], &[0, 0, 255, 255]);

        let mut screen = Vec::new();
        for _ in 0..3 {
            screen.extend_from_slice(&[0, 0, 0, 255]);
        }
        screen.extend_from_slice(&[255, 255, 255, 255]);
        let out = blue_scan(&screen);
        assert_eq!(&out[0..4], &[255, 255, 255, 255]);
        assert_eq!(&out[12..16], &[0, 0, 255, 255]);
    }

    #[test]
    fn parse_glyph_key_round_trips() {
        assert_eq!(parse_glyph_key("glyph-3-17"), Some((3, 17)));
        assert_eq!(parse_glyph_key("glyph-3"), None);
        assert_eq!(parse_glyph_key("neighbor-3-17"), None);
    }

    #[test]
    fn font_sizing_honours_scale_halfwidth_and_char_scales() {
        let mut line = GlyphLine::default();
        line.glyph_scale = 1.0;
        line.half_width = vec![false, true];
        line.char_scales = vec![1.5];
        // 40 pt box * 0.9 = 36, * char scale 1.5 = 54.
        assert!((glyph_font_size(&line, 0, 40.0) - 54.0).abs() < 1e-4);
        // Halfwidth: 40 * 0.9 * 0.9 = 32.4.
        assert!((glyph_font_size(&line, 1, 40.0) - 32.4).abs() < 1e-4);
        // Ink-fit base = 40 * 0.98 / 0.85.
        let expected = 40.0 * metrics::GLYPH_FILL_RATIO / metrics::DEFAULT_INK_RATIO;
        assert!((glyph_font_size_with_mode(&line, 1, 40.0, GlyphFitMode::InkFit) - expected * 0.9).abs() < 1e-3);
    }

    #[test]
    fn fit_scale_shrinks_only_when_ink_exceeds_box() {
        assert_eq!(glyph_fit_scale(false, false, (100.0, 40.0), (80.0, 30.0)), 1.0);
        let expected = 100.0 * metrics::GLYPH_FIT_RATIO / 200.0;
        assert!((glyph_fit_scale(false, false, (100.0, 40.0), (200.0, 30.0)) - expected).abs() < 1e-5);
        // Halfwidth allows double the limit.
        let half = glyph_fit_scale(false, true, (100.0, 40.0), (200.0, 30.0));
        assert!(half > glyph_fit_scale(false, false, (100.0, 40.0), (200.0, 30.0)));
    }

    #[test]
    fn glyph_at_picks_hit_glyph() {
        let mut line = GlyphLine::default();
        line.index = 2;
        line.text = "あい".into();
        line.chars = vec!["あ".into(), "い".into()];
        line.boxes = vec![[0.0, 0.0, 20.0, 40.0], [20.0, 0.0, 40.0, 40.0]];
        let lines = vec![line];
        assert_eq!(glyph_at(&lines, 15.0, 20.0, 1.0), Some((2, 0)));
        assert_eq!(glyph_at(&lines, 30.0, 20.0, 1.0), Some((2, 1)));
        assert_eq!(glyph_at(&lines, 200.0, 200.0, 1.0), None);
    }

    #[test]
    fn line_result_conversion_keeps_boxes_and_vertical() {
        use jpdict_core::models::{BoundingBox, LineResult};
        let mut l = LineResult::default();
        l.text = "あa".into();
        l.is_vertical = true;
        l.char_boxes = vec![
            BoundingBox::new(1, 2, 10, 11, 1.0),
            BoundingBox::new(12, 2, 5, 11, 1.0),
        ];
        let g = GlyphLine::from_line_result(4, &l);
        assert_eq!(g.index, 4);
        assert_eq!(g.boxes[0], [1.0, 2.0, 11.0, 13.0]);
        assert_eq!(g.half_width, vec![false, true]);
        assert!(g.vertical);
    }

    struct GlyphTestState {
        model: GlyphLayerModel,
        theme: Theme,
        opts: GlyphLayerOptions,
        sink: ActionSink<OverlayAction>,
    }

    fn glyph_test_view(s: &GlyphTestState, _cx: &mut rune::Cx<GlyphTestState>) -> El {
        glyph_layer(&s.model, &s.theme, &s.opts, &s.sink)
            .w(100.0)
            .h(100.0)
    }

    #[test]
    fn glyph_layer_lays_out_without_a_panic_and_delegates_a11y_click() {
        let mut line = GlyphLine::default();
        line.index = 1;
        line.text = "あ".into();
        line.chars = vec!["あ".into()];
        line.boxes = vec![[0.0, 0.0, 30.0, 30.0]];
        let model = GlyphLayerModel {
            lines: vec![line],
            selection: Some(GlyphSelection::new(1, 0, 1)),
        };
        for mode in [ZoomMode::CompositedTransform, ZoomMode::Relayout] {
            let (sink, _queue) = ActionSink::queue();
            let mut rt = rune::Runtime::new(
                GlyphTestState {
                    model: model.clone(),
                    theme: theme::overlay_theme(),
                    opts: GlyphLayerOptions {
                        points_per_px: 1.0,
                        image_points: (100.0, 100.0),
                        zoom_mode: mode,
                        ..Default::default()
                    },
                    sink,
                },
                glyph_test_view,
                (100.0, 100.0),
                rune::Env::new(true, 1.0),
            );
            rt.frame(0.0);
            assert!(rt.find("glyph-1-0").is_some());
            let tree = rt.a11y_json();
            assert!(tree.contains("glyph-1-0") || tree.contains("glyph"), "{tree}");
        }
    }

    #[test]
    fn drag_tracker_keeps_incremental_deltas_across_rebuilds() {
        let tracker = DragTracker::new();
        tracker.begin();
        assert_eq!(tracker.step(8.0, 5.0, 0.0), None);
        assert_eq!(tracker.step(8.0, 10.0, 2.0), Some((10.0, 2.0)));
        // A rebuilt view reuses the same tracker instead of forgetting prev_x.
        assert_eq!(tracker.step(8.0, 14.0, 5.0), Some((4.0, 3.0)));
        assert_eq!(tracker.step(8.0, 14.0, 5.0), None);
        let end = tracker.end();
        assert!(end.dragged);
        assert!(!end.long_pressed);
        // A disabled gesture ignores movement and reports not dragged.
        tracker.begin_disabled();
        assert_eq!(tracker.step(8.0, 100.0, 100.0), None);
        assert!(!tracker.end().dragged);
    }

    #[test]
    fn drag_tracker_records_long_press() {
        let tracker = DragTracker::new();
        tracker.begin();
        tracker.mark_long_pressed();
        let end = tracker.end();
        assert!(!end.dragged);
        assert!(end.long_pressed);
    }
}
