//! Shared glyph geometry and sizing helpers used by both Rune views.
//!
//! Ports the pure pieces that previously lived in the mobile Rune view
//! (`glyph_rect`, `nearest_glyph`, `glyph_font_size`), the old mobile
//! `LineOverlayView` fit-to-box rule, the PC viewer's ink-fit rule, and the
//! vertical presentation-form helper.

use crate::models::{BoundingBox, LineResult, RotatedBox};
use crate::overlay::image_refit::Refit;
use crate::util::japanese::{is_half_width, to_vertical_glyph};

/// Mobile `LineOverlayView.ASCII_GLYPH_SCALE` (#49): halfwidth trim applied on
/// top of the line's text size.
pub const ASCII_GLYPH_SCALE: f32 = 0.9;
/// Mobile `LineOverlayView.BOX_FIT_SCALE_FLOOR`: never shrink a jammed glyph
/// below 85% of its line's paint size.
pub const BOX_FIT_SCALE_FLOOR: f32 = 0.85;
/// PC viewer glyph-fit ratio (box dimensions are multiplied by this before
/// comparing against the measured ink).
pub const GLYPH_FIT_RATIO: f32 = 0.92;
/// PC viewer fill ratio / default ink ratio (`line_text_px`).
pub const GLYPH_FILL_RATIO: f32 = 0.98;
pub const DEFAULT_INK_RATIO: f32 = 0.85;
/// Mobile `LineOverlayView.paintSizeFor`: `0.90 × box height × glyphScale`.
pub const GLYPH_PAINT_RATIO: f32 = 0.90;

/// Mobile `LineResult.glyphSizePx()` alias.
pub fn line_glyph_px(line: &LineResult) -> f32 {
    line.glyph_size_px()
}

/// Old mobile `LineOverlayView.paintSizeFor`: text size for a line at
/// `0.90 × tallest char box × glyphScale`, falling back to the caller's
/// `fixed_size` when the line has no boxes.
pub fn paint_size_for(line: &LineResult, fixed_size: f32) -> f32 {
    let box_height = line
        .char_boxes
        .iter()
        .map(|b| b.h as f32)
        .fold(0.0f32, f32::max);
    let basis = if box_height > 0.0 {
        box_height
    } else {
        fixed_size
    };
    basis * GLYPH_PAINT_RATIO * line.glyph_scale.max(0.1)
}

/// PC viewer `line_text_px`: the font pixel size a line's glyphs are drawn at
/// in image pixels (`line_glyph_px × GLYPH_FILL_RATIO / DEFAULT_INK_RATIO`).
pub fn line_text_px(line: &LineResult) -> f32 {
    line_glyph_px(line) * GLYPH_FILL_RATIO / DEFAULT_INK_RATIO
}

/// Shared Rune UI per-glyph font size: old mobile `box_h * 0.90 * glyph_scale`
/// with the halfwidth trim and `char_scales[i]`, floored at 6 points.
pub fn glyph_font_size(
    box_h: f32,
    glyph_scale: f32,
    char_scale: Option<f32>,
    is_half_width: bool,
) -> f32 {
    let mut size = box_h * GLYPH_PAINT_RATIO * glyph_scale.max(0.1);
    if is_half_width {
        size *= ASCII_GLYPH_SCALE;
    }
    if let Some(scale) = char_scale {
        size *= scale.clamp(0.1, 2.0);
    }
    size.max(6.0)
}

/// PC viewer `glyph_fit_scale`: shrink-to-box factor from measured ink
/// (no floor — the PC painter's measured path).
pub fn glyph_fit_scale(
    is_vertical: bool,
    is_half: bool,
    cell: (f32, f32),
    ink: (f32, f32),
) -> f32 {
    let limit = if is_vertical { cell.1 } else { cell.0 } * GLYPH_FIT_RATIO;
    let limit = if is_half { limit * 2.0 } else { limit };
    let measured = if is_vertical { ink.1 } else { ink.0 };
    if measured > limit {
        limit / measured
    } else {
        1.0
    }
}

/// Old mobile `LineOverlayView` fit-to-box rule with the
/// [`BOX_FIT_SCALE_FLOOR`] clamp: `glyph_ink` is the measured text bounds and
/// `cell` is the char box `(width, height)`. Halfwidth glyphs get double the
/// width/height limit.
pub fn glyph_box_fit_scale(
    is_vertical: bool,
    is_half: bool,
    cell: (f32, f32),
    glyph_ink: (f32, f32),
) -> f32 {
    let max_w = cell.0 * GLYPH_FIT_RATIO;
    let max_h = cell.1 * GLYPH_FIT_RATIO;
    let raw = if is_vertical {
        let limit = if is_half { max_h * 2.0 } else { max_h };
        if glyph_ink.1 > limit {
            limit / glyph_ink.1.max(1.0)
        } else {
            1.0
        }
    } else {
        let limit = if is_half { max_w * 2.0 } else { max_w };
        if glyph_ink.0 > limit {
            limit / glyph_ink.0.max(1.0)
        } else {
            1.0
        }
    };
    raw.max(BOX_FIT_SCALE_FLOOR)
}

/// Combined draw scale: box fit × halfwidth trim × tree-line char scale.
pub fn glyph_draw_scale(fit_scale: f32, is_half_width: bool, char_scale: f32) -> f32 {
    fit_scale
        * if is_half_width { ASCII_GLYPH_SCALE } else { 1.0 }
        * char_scale.clamp(0.1, 2.0)
}

/// Mobile Rune `glyph_rect`: a glyph's padded hit box `(x, y, w, h)` in image
/// points, padded `0.15 × box_h` clamped to `2..=8` points.
pub fn glyph_rect_points(b: [f32; 4], points_per_px: f32) -> (f32, f32, f32, f32) {
    let box_x = b[0] * points_per_px;
    let box_y = b[1] * points_per_px;
    let box_w = ((b[2] - b[0]) * points_per_px).max(1.0);
    let box_h = ((b[3] - b[1]) * points_per_px).max(1.0);
    let pad = (box_h * 0.15).clamp(2.0, 8.0);
    (
        box_x - pad,
        box_y - pad,
        box_w + pad * 2.0,
        box_h + pad * 2.0,
    )
}

/// The same padded hit box in image-pixel space for a density (points per
/// image pixel `pp = 1/density`), used by [`crate::overlay_session::OverlaySession::nearest_glyph`].
pub fn glyph_hit_rect_image(b: &BoundingBox, density: f32) -> (f32, f32, f32, f32) {
    let pp = 1.0 / density.max(0.1);
    let (x, y, w, h) = glyph_rect_points(
        [
            b.x as f32,
            b.y as f32,
            b.right() as f32,
            b.bottom() as f32,
        ],
        pp,
    );
    // Convert the padded points rect back to image pixels by dividing by pp.
    (x / pp, y / pp, w / pp, h / pp)
}

/// Choose the candidate whose padded rect contains `(x, y)` and whose rect
/// centre is nearest the point; ties prefer the smaller rect, then the
/// earliest candidate.
pub fn nearest_glyph(
    candidates: impl IntoIterator<Item = (usize, usize, (f32, f32, f32, f32))>,
    x: f32,
    y: f32,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, f32, f32)> = None;
    for (line, char_idx, (rx, ry, rw, rh)) in candidates {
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
            best = Some((line, char_idx, dist2, area));
        }
    }
    best.map(|(line, char_idx, _, _)| (line, char_idx))
}

/// Vertical presentation form (shared with PC chips and mobile `vert`).
pub fn vertical_glyph(ch: char) -> char {
    to_vertical_glyph(ch)
}

/// Transform every character of `text` to its vertical presentation form.
pub fn vertical_text(text: &str) -> String {
    text.chars().map(to_vertical_glyph).collect()
}

/// Mobile chip rule: vertical presentation forms only in landscape.
pub fn chip_text(text: &str, is_landscape: bool) -> String {
    if is_landscape {
        vertical_text(text)
    } else {
        text.to_string()
    }
}

/// True when the character is halfwidth (ASCII / halfwidth katakana), the
/// app's shared classification.
pub fn is_halfwidth(ch: char) -> bool {
    is_half_width(ch)
}

/// Transform a rotated frame through an image re-fit transform corner by
/// corner and rebuild the frame (exact for the uniform-scale + translation
/// re-fit; approximate for a non-uniform container change).
pub fn refit_rotated_box(quad: &RotatedBox, refit: &Refit) -> RotatedBox {
    if refit.is_identity() {
        return *quad;
    }
    let corners = quad.corners();
    let moved: [(f32, f32); 4] =
        std::array::from_fn(|i| (refit.fx(corners[i].0), refit.fy(corners[i].1)));
    let cx = (moved[0].0 + moved[1].0 + moved[2].0 + moved[3].0) / 4.0;
    let cy = (moved[0].1 + moved[1].1 + moved[2].1 + moved[3].1) / 4.0;
    let ex = (moved[1].0 - moved[0].0, moved[1].1 - moved[0].1);
    let ey = (moved[3].0 - moved[0].0, moved[3].1 - moved[0].1);
    let w = (ex.0 * ex.0 + ex.1 * ex.1).sqrt().max(1.0);
    let h = (ey.0 * ey.0 + ey.1 * ey.1).sqrt().max(1.0);
    let angle = ex.1.atan2(ex.0);
    RotatedBox::new(cx, cy, w, h, angle, quad.confidence)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyph_rect_pads_the_box() {
        // 40x80 px box at 0.5 pt/px -> 20x40 pt, pad (40*0.15).clamp(2, 8) = 6.
        assert_eq!(
            glyph_rect_points([100.0, 100.0, 140.0, 180.0], 0.5),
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
    fn glyph_font_size_applies_glyph_scale_halfwidth_trim_and_char_scale() {
        // box_h 40, glyph_scale 1, halfwidth false -> 36.
        assert!((glyph_font_size(40.0, 1.0, None, false) - 36.0).abs() < 1e-4);
        // halfwidth trim 0.9 -> 32.4.
        assert!((glyph_font_size(40.0, 1.0, None, true) - 32.4).abs() < 1e-4);
        // glyph_scale 2 -> 72, char scale 0.5 -> 36.
        assert!((glyph_font_size(40.0, 2.0, Some(0.5), false) - 36.0).abs() < 1e-4);
        // Floor of 6 points for tiny boxes.
        assert_eq!(glyph_font_size(1.0, 1.0, None, false), 6.0);
    }

    #[test]
    fn paint_size_uses_the_tallest_box_or_fixed_size_fallback() {
        let mut line = LineResult::default();
        line.char_boxes = vec![
            BoundingBox::new(0, 0, 10, 30, 1.0),
            BoundingBox::new(10, 0, 10, 50, 1.0),
        ];
        assert!((paint_size_for(&line, 99.0) - 45.0).abs() < 1e-4);
        let empty = LineResult::default();
        assert!((paint_size_for(&empty, 100.0) - 90.0).abs() < 1e-4);
        let mut scaled = line.clone();
        scaled.glyph_scale = 0.5;
        assert!((paint_size_for(&scaled, 99.0) - 22.5).abs() < 1e-4);
    }

    #[test]
    fn fit_scales_shrink_when_ink_exceeds_the_box_and_mobile_clamps_to_floor() {
        // Horizontal: box 100 wide, limit 92; ink 184 -> 0.5.
        assert_eq!(glyph_fit_scale(false, false, (100.0, 40.0), (184.0, 40.0)), 0.5);
        // Halfwidth doubles the limit -> 1.0.
        assert_eq!(glyph_fit_scale(false, true, (100.0, 40.0), (184.0, 40.0)), 1.0);
        // Mobile fit clamps at 0.85.
        assert_eq!(
            glyph_box_fit_scale(false, false, (100.0, 40.0), (184.0, 40.0)),
            0.85
        );
        assert_eq!(glyph_box_fit_scale(false, false, (100.0, 40.0), (20.0, 40.0)), 1.0);
        // Combined draw scale applies the halfwidth trim and char scale.
        assert!((glyph_draw_scale(1.0, true, 0.5) - 0.45).abs() < 1e-4);
    }

    #[test]
    fn line_glyph_px_prefers_the_rotated_frames_cross_axis() {
        let mut line = LineResult::default();
        line.char_boxes = vec![BoundingBox::new(0, 0, 10, 30, 1.0)];
        assert_eq!(line.glyph_size_px(), 30.0);
        line.quad = Some(RotatedBox::new(20.0, 20.0, 40.0, 30.0, 0.0, 1.0));
        line.crop_w = 40;
        line.crop_h = 30;
        assert_eq!(line.glyph_size_px(), 30.0);
        line.is_vertical = true;
        assert_eq!(line.glyph_size_px(), 40.0);
        assert_eq!(line.tilt_deg(), 0.0);
    }

    #[test]
    fn vertical_forms_and_landscape_chip_text_match_the_pc_rule() {
        assert_eq!(vertical_glyph('ー'), '︱');
        assert_eq!(chip_text("あー", true), "あ︱");
        assert_eq!(chip_text("あー", false), "あー");
    }
}
