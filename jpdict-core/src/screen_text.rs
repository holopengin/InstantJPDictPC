//! Pure screen-text (`#106`) layout, ink-profile and routing helpers.
//!
//! Ports the Android-free logic from mobile `ScreenTextPlan.kt`,
//! `ScreenTextInkProfile.kt`, `ScreenTextInk.kt` and `ScreenTextRoute.kt`:
//!
//! * routing detected boxes against accessibility-tree nodes (`plan`),
//! * per-character boxes for a node's own string — proportional extent model,
//!   measured advances, platform-line breaks, ink-height fit and per-character
//!   scales (`char_boxes_at` / `char_boxes`),
//! * ink profile → sustained larger runs → per-character scales,
//! * the sampled-ink decision (`has_ink`),
//! * the routing result that installs node lines and keeps OCR for uncovered
//!   boxes (`route`).
//!
//! All rectangles are [`BoundingBox`] (origin + extent); indices are Rust
//! `char` indices (the same units as [`crate::models::LineResult::text`]).
//! Android-only pieces — reading `AccessibilityNodeInfo`, sampling a `Bitmap`,
//! and `StaticLayout` line breaking — stay in the host and pass their results
//! in as closures or `line_ranges`.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::models::{BoundingBox, RotatedBox};
use crate::overlay::image_refit::round_to_i32;

// ---------------------------------------------------------------------------
// ScreenTextPlan
// ---------------------------------------------------------------------------

/// One accessibility-tree text node, already filtered by the caller to a
/// visible, Japanese-bearing leaf carrying its own text.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ScreenTextNode {
    pub text: String,
    pub rect: BoundingBox,
}

impl ScreenTextNode {
    pub fn new(text: impl Into<String>, rect: BoundingBox) -> Self {
        Self {
            text: text.into(),
            rect,
        }
    }
}

/// Which detected boxes the tree answers for, which nodes detection missed,
/// and which boxes still have to be recognised. Keys/indices address the
/// caller's arguments as given.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ScreenTextRouting {
    pub node_paid: BTreeMap<usize, usize>,
    pub recovered: Vec<usize>,
    pub recognise: Vec<usize>,
}

/// One detect box with its optional rotated frame (mobile `LineBox`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ScreenTextBox {
    pub rect: BoundingBox,
    pub quad: Option<RotatedBox>,
}

impl ScreenTextBox {
    pub fn of(rect: BoundingBox) -> Self {
        Self { rect, quad: None }
    }

    pub fn new(rect: BoundingBox, quad: Option<RotatedBox>) -> Self {
        Self { rect, quad }
    }

    pub fn is_rotated(&self) -> bool {
        self.quad.is_some()
    }
}

/// Pure port of mobile `ScreenTextPlan`.
pub struct ScreenTextPlan;

impl ScreenTextPlan {
    // ── widths ─────────────────────────────────────────────────────────────
    pub const FULLWIDTH_EXTENT: f32 = 1.0;
    pub const HALFWIDTH_EXTENT: f32 = 0.5;
    pub const ASCII_LAST: u32 = 0x7F;
    pub const HALFWIDTH_KANA_FIRST: u32 = 0xFF61;
    pub const HALFWIDTH_KANA_LAST: u32 = 0xFF9F;

    /// Default width predicate: ASCII and halfwidth kana are halfwidth,
    /// everything else fullwidth.
    pub fn is_full_width(ch: char) -> bool {
        let code = ch as u32;
        code > Self::ASCII_LAST
            && (code < Self::HALFWIDTH_KANA_FIRST || code > Self::HALFWIDTH_KANA_LAST)
    }

    // ── routing ────────────────────────────────────────────────────────────
    pub fn plan(
        boxes: &[BoundingBox],
        nodes: &[ScreenTextNode],
        window: &BoundingBox,
    ) -> ScreenTextRouting {
        let answering: Vec<usize> = nodes
            .iter()
            .enumerate()
            .filter_map(|(i, node)| Self::can_answer(node, window).then_some(i))
            .collect();

        let mut node_paid: BTreeMap<usize, usize> = BTreeMap::new();
        for (box_index, box_) in boxes.iter().enumerate() {
            if let Some(owner) = Self::most_specific(&answering, nodes, box_) {
                node_paid.insert(box_index, owner);
            }
        }
        let paid_nodes: BTreeSet<usize> = node_paid.values().copied().collect();
        let recovered: Vec<usize> = answering
            .iter()
            .copied()
            .filter(|index| !paid_nodes.contains(index))
            .collect();
        let recognise: Vec<usize> = boxes
            .iter()
            .enumerate()
            .filter_map(|(i, _)| (!node_paid.contains_key(&i)).then_some(i))
            .collect();
        ScreenTextRouting {
            node_paid,
            recovered,
            recognise,
        }
    }

    fn can_answer(node: &ScreenTextNode, window: &BoundingBox) -> bool {
        !node.text.is_empty() && Self::has_area(&node.rect) && Self::intersects(&node.rect, window)
    }

    fn most_specific(
        candidates: &[usize],
        nodes: &[ScreenTextNode],
        box_: &BoundingBox,
    ) -> Option<usize> {
        let mut best: Option<usize> = None;
        let mut best_area = i64::MAX;
        for &index in candidates {
            if !Self::centre_inside(&nodes[index].rect, box_) {
                continue;
            }
            let area = Self::area(&nodes[index].rect);
            if area < best_area {
                best = Some(index);
                best_area = area;
            }
        }
        best
    }

    fn centre_inside(rect: &BoundingBox, box_: &BoundingBox) -> bool {
        rect.left() <= box_.center_x()
            && box_.center_x() < rect.right()
            && rect.top() <= box_.center_y()
            && box_.center_y() < rect.bottom()
    }

    fn intersects(a: &BoundingBox, b: &BoundingBox) -> bool {
        a.left() < b.right() && a.right() > b.left() && a.top() < b.bottom() && a.bottom() > b.top()
    }

    fn area(rect: &BoundingBox) -> i64 {
        rect.width() as i64 * rect.height() as i64
    }

    fn has_area(rect: &BoundingBox) -> bool {
        rect.width() > 0 && rect.height() > 0
    }

    // ── character geometry ─────────────────────────────────────────────────
    pub const MIN_TEXT_ROW_ASPECT: f32 = 1.4;

    /// The visual rows of a node: boxes whose centre lies inside `node_rect`,
    /// clipped to it and sorted top-to-bottom, left-to-right.
    pub fn visual_rows(node_rect: &BoundingBox, line_boxes: &[BoundingBox]) -> Vec<BoundingBox> {
        let mut rows: Vec<BoundingBox> = line_boxes
            .iter()
            .filter_map(|box_| {
                if !Self::centre_inside(node_rect, box_) {
                    return None;
                }
                let clipped = Self::clip(box_, node_rect);
                Self::has_area(&clipped).then_some(clipped)
            })
            .collect();
        rows.sort_by_key(|rect| (rect.top(), rect.left()));
        rows
    }

    /// The visual rows minus non-text shapes (icons/controls): a row must be
    /// at least [`Self::MIN_TEXT_ROW_ASPECT`] times wider than tall.
    pub fn text_rows(node_rect: &BoundingBox, line_boxes: &[BoundingBox]) -> Vec<BoundingBox> {
        Self::visual_rows(node_rect, line_boxes)
            .into_iter()
            .filter(|rect| rect.width() as f32 >= Self::MIN_TEXT_ROW_ASPECT * rect.height() as f32)
            .collect()
    }

    /// One box per visible character of `text` (whitespace gets no box), laid
    /// out with the proportional fullwidth/halfwidth extent model.
    pub fn char_boxes(
        text: &str,
        node_rect: &BoundingBox,
        line_boxes: &[BoundingBox],
    ) -> Vec<BoundingBox> {
        Self::char_boxes_at(text, node_rect, line_boxes)
            .into_iter()
            .flatten()
            .collect()
    }

    /// Positionally aligned variant of [`Self::char_boxes`]: `None` where the
    /// character is whitespace / not drawn.
    pub fn char_boxes_at(
        text: &str,
        node_rect: &BoundingBox,
        line_boxes: &[BoundingBox],
    ) -> Vec<Option<BoundingBox>> {
        Self::char_boxes_at_full(text, node_rect, line_boxes, None, None, None, None, None)
    }

    /// Full layout entry point matching mobile `ScreenTextPlan.charBoxesAt`:
    /// optional custom width predicate, measured advances, platform line
    /// ranges, ink-height measurer and per-character scales.
    #[allow(clippy::too_many_arguments)]
    pub fn char_boxes_at_full(
        text: &str,
        node_rect: &BoundingBox,
        line_boxes: &[BoundingBox],
        is_full_width: Option<&dyn Fn(char) -> bool>,
        advance_of: Option<&dyn Fn(char) -> f32>,
        line_ranges: Option<&[Range<usize>]>,
        ink_height_of: Option<&dyn Fn(&str) -> f32>,
        char_scales: Option<&[f32]>,
    ) -> Vec<Option<BoundingBox>> {
        let chars: Vec<char> = text.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }
        let mut rows = Self::text_rows(node_rect, line_boxes);
        if rows.is_empty() {
            rows = Self::single_row(node_rect);
        }
        if rows.is_empty() {
            return vec![None; chars.len()];
        }
        if let Some(advance) = advance_of {
            return Self::measured_boxes(
                text,
                &chars,
                &rows,
                advance,
                line_ranges,
                ink_height_of,
                char_scales,
            );
        }

        let default_full = |ch: char| Self::is_full_width(ch);
        let full = is_full_width.unwrap_or(&default_full);
        let extents: Vec<f32> = chars.iter().map(|ch| Self::extent_of(*ch, full)).collect();
        let total_extent: f32 = extents.iter().sum();
        if total_extent <= 0.0 {
            return vec![None; chars.len()];
        }
        let px_per_em = rows.iter().map(|r| r.width() as f32).sum::<f32>() / total_extent;

        let last_row = rows.len() - 1;
        let mut row = 0usize;
        let mut row_extent = 0.0f32;
        let mut row_chars: Vec<Vec<usize>> = vec![Vec::new(); rows.len()];
        for (i, ch) in chars.iter().enumerate() {
            if Self::is_line_break(*ch) {
                if row < last_row {
                    row += 1;
                    row_extent = 0.0;
                }
                continue;
            }
            let extent = extents[i];
            if row < last_row
                && !Self::fits_in_row(row_extent, extent, rows[row].width(), px_per_em)
            {
                row += 1;
                row_extent = 0.0;
            }
            row_chars[row].push(i);
            row_extent += extent;
        }

        let mut out: Vec<Option<BoundingBox>> = vec![None; chars.len()];
        for r in 0..=last_row {
            let indices = &row_chars[r];
            if indices.is_empty() {
                continue;
            }
            let total_for_row: f32 = indices.iter().map(|&i| extents[i]).sum();
            let mut row_extent_so_far = 0.0f32;
            let mut prev_edge = rows[r].left();
            for &i in indices {
                row_extent_so_far += extents[i];
                let edge = round_to_i32(
                    rows[r].left() as f32
                        + rows[r].width() as f32 * (row_extent_so_far / total_for_row),
                )
                .clamp(rows[r].left(), rows[r].right());
                if Self::has_ink(chars[i]) {
                    out[i] = Some(BoundingBox::from_ltrb(
                        prev_edge,
                        rows[r].top(),
                        edge,
                        rows[r].bottom(),
                    ));
                }
                prev_edge = edge;
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn measured_boxes(
        text: &str,
        chars: &[char],
        rows: &[BoundingBox],
        advance_of: &dyn Fn(char) -> f32,
        line_ranges: Option<&[Range<usize>]>,
        ink_height_of: Option<&dyn Fn(&str) -> f32>,
        char_scales: Option<&[f32]>,
    ) -> Vec<Option<BoundingBox>> {
        if let Some(lines) = line_ranges {
            if lines.len() == rows.len() {
                return Self::native_boxes(
                    text,
                    chars,
                    rows,
                    advance_of,
                    lines,
                    ink_height_of,
                    char_scales,
                );
            }
        }
        let scale = Self::measured_scale(text, rows, advance_of, None, ink_height_of);
        let mut out: Vec<Option<BoundingBox>> = vec![None; chars.len()];
        let last_row = rows.len() - 1;
        let mut row = 0usize;
        let mut x = rows[0].left() as f32;
        for (i, ch) in chars.iter().enumerate() {
            if Self::is_line_break(*ch) {
                if row < last_row {
                    row += 1;
                }
                x = rows[row].left() as f32;
                continue;
            }
            let advance = advance_of(*ch) * scale * Self::char_scale_at(char_scales, i);
            if row < last_row
                && x > rows[row].left() as f32
                && x + advance > rows[row].right() as f32
            {
                row += 1;
                x = rows[row].left() as f32;
            }
            if Self::has_ink(*ch) {
                out[i] = Some(BoundingBox::from_ltrb(
                    round_to_i32(x),
                    rows[row].top(),
                    round_to_i32(x + advance),
                    rows[row].bottom(),
                ));
            }
            x += advance;
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn native_boxes(
        text: &str,
        chars: &[char],
        rows: &[BoundingBox],
        advance_of: &dyn Fn(char) -> f32,
        lines: &[Range<usize>],
        ink_height_of: Option<&dyn Fn(&str) -> f32>,
        char_scales: Option<&[f32]>,
    ) -> Vec<Option<BoundingBox>> {
        let fit = Self::measured_scale(text, rows, advance_of, Some(lines), ink_height_of);
        let mut out: Vec<Option<BoundingBox>> = vec![None; chars.len()];
        for (i, line) in lines.iter().enumerate().take(rows.len()) {
            let mut x = rows[i].left() as f32;
            for j in line.clone() {
                if j >= chars.len() {
                    continue;
                }
                let ch = chars[j];
                let advance = advance_of(ch) * fit * Self::char_scale_at(char_scales, j);
                if Self::has_ink(ch) {
                    out[j] = Some(BoundingBox::from_ltrb(
                        round_to_i32(x),
                        rows[i].top(),
                        round_to_i32(x + advance),
                        rows[i].bottom(),
                    ));
                }
                x += advance;
            }
        }
        out
    }

    fn char_scale_at(char_scales: Option<&[f32]>, i: usize) -> f32 {
        char_scales
            .and_then(|scales| scales.get(i).copied())
            .unwrap_or(1.0)
    }

    /// The line size (multiple of the size advances were measured at) that fits
    /// every row in both width and measured ink height. Tightest fit wins; 1
    /// when nothing can be measured.
    pub fn measured_scale(
        text: &str,
        rows: &[BoundingBox],
        advance_of: &dyn Fn(char) -> f32,
        line_ranges: Option<&[Range<usize>]>,
        ink_height_of: Option<&dyn Fn(&str) -> f32>,
    ) -> f32 {
        if rows.is_empty() {
            return 1.0;
        }
        let chars: Vec<char> = text.chars().collect();
        let mut best = f32::MAX;
        let mut measured = false;

        fn consider(
            best: &mut f32,
            measured: &mut bool,
            need: f32,
            width_px: i32,
            line_text: Option<&str>,
            height_px: i32,
            ink_height_of: Option<&dyn Fn(&str) -> f32>,
        ) {
            if need > 0.0 && width_px > 0 {
                *measured = true;
                *best = best.min(width_px as f32 / need);
            }
            if let (Some(ink_height_of), Some(line_text), true) =
                (ink_height_of, line_text, height_px > 0)
            {
                let ink = ink_height_of(line_text);
                if ink > 0.0 {
                    *measured = true;
                    *best = best.min(height_px as f32 / ink);
                }
            }
        }

        if let Some(lines) = line_ranges {
            if lines.len() == rows.len() {
                for (i, line) in lines.iter().enumerate() {
                    let mut need = 0.0f32;
                    for j in line.clone() {
                        if j < chars.len() && !Self::is_line_break(chars[j]) {
                            need += advance_of(chars[j]);
                        }
                    }
                    let line_text = Self::text_in(&chars, line);
                    consider(
                        &mut best,
                        &mut measured,
                        need,
                        rows[i].width(),
                        Some(&line_text),
                        rows[i].height(),
                        ink_height_of,
                    );
                }
                return if measured { best } else { 1.0 };
            }
        }

        let segments: Vec<&str> = text.split('\n').collect();
        if segments.len() == rows.len() {
            for (i, segment) in segments.iter().enumerate() {
                consider(
                    &mut best,
                    &mut measured,
                    Self::natural(segment, advance_of),
                    rows[i].width(),
                    Some(segment),
                    rows[i].height(),
                    ink_height_of,
                );
            }
        } else {
            let need = Self::natural(text, advance_of);
            let total_width: i32 = rows.iter().map(|r| r.width()).sum();
            let max_height = rows.iter().map(|r| r.height()).max().unwrap_or(0);
            consider(
                &mut best,
                &mut measured,
                need,
                total_width,
                Some(text),
                max_height,
                ink_height_of,
            );
        }
        if measured {
            best
        } else {
            1.0
        }
    }

    /// The size the text's ink height implies from the tallest row.
    pub fn ink_height_fit(
        text: &str,
        rows: &[BoundingBox],
        ink_height_of: &dyn Fn(&str) -> f32,
    ) -> f32 {
        if rows.is_empty() || text.is_empty() {
            return 1.0;
        }
        let ink = ink_height_of(text);
        if ink <= 0.0 {
            return 1.0;
        }
        let target = rows.iter().map(|r| r.height()).max().unwrap_or(0);
        if target <= 0 {
            return 1.0;
        }
        target as f32 / ink
    }

    fn text_in(chars: &[char], range: &Range<usize>) -> String {
        range
            .clone()
            .filter_map(|i| chars.get(i).copied())
            .collect()
    }

    fn natural(text: &str, advance_of: &dyn Fn(char) -> f32) -> f32 {
        text.chars()
            .filter(|ch| !Self::is_line_break(*ch))
            .map(|ch| advance_of(ch))
            .sum()
    }

    fn single_row(node_rect: &BoundingBox) -> Vec<BoundingBox> {
        if Self::has_area(node_rect) {
            vec![node_rect.clone()]
        } else {
            Vec::new()
        }
    }

    fn extent_of(ch: char, is_full_width: &dyn Fn(char) -> bool) -> f32 {
        if Self::is_line_break(ch) {
            0.0
        } else if is_full_width(ch) {
            Self::FULLWIDTH_EXTENT
        } else {
            Self::HALFWIDTH_EXTENT
        }
    }

    fn is_line_break(ch: char) -> bool {
        ch == '\n'
    }

    fn has_ink(ch: char) -> bool {
        !ch.is_whitespace()
    }

    fn fits_in_row(row_extent: f32, char_extent: f32, row_width_px: i32, px_per_em: f32) -> bool {
        (row_extent + char_extent) * px_per_em <= row_width_px as f32 || row_extent <= 0.0
    }

    fn clip(box_: &BoundingBox, bounds: &BoundingBox) -> BoundingBox {
        BoundingBox::from_ltrb(
            box_.left().max(bounds.left()),
            box_.top().max(bounds.top()),
            box_.right().min(bounds.right()),
            box_.bottom().min(bounds.bottom()),
        )
    }

    /// Rust strings are always well-formed UTF-8, so no lone surrogate can
    /// exist; kept for API parity with mobile `ScreenTextPlan.wellFormed`.
    pub fn well_formed(text: &str) -> String {
        text.to_string()
    }

    // ── elision / fit check ────────────────────────────────────────────────
    pub const MIN_EM_RATIO: f32 = 0.85;
    pub const FIT_SLACK: f32 = 1.05;

    /// What share of `box_`'s area lies inside `rect`, `0..=1`.
    pub fn overlap_share(box_: &BoundingBox, rect: &BoundingBox) -> f32 {
        let w = box_.right().min(rect.right()) - box_.left().max(rect.left());
        let h = box_.bottom().min(rect.bottom()) - box_.top().max(rect.top());
        if w <= 0 || h <= 0 {
            return 0.0;
        }
        let box_area = box_.width() as i64 * box_.height() as i64;
        if box_area <= 0 {
            return 0.0;
        }
        (w as i64 * h as i64) as f32 / box_area as f32
    }

    /// The prefix of `text` that can plausibly be drawn inside `node_rect`.
    pub fn visible_prefix(
        text: &str,
        node_rect: &BoundingBox,
        line_boxes: &[BoundingBox],
        is_full_width: &dyn Fn(char) -> bool,
    ) -> String {
        let mut rows = Self::text_rows(node_rect, line_boxes);
        if rows.is_empty() {
            rows = vec![node_rect.clone()];
        }
        let chars: Vec<char> = text.chars().collect();
        let mut row = 0usize;
        let mut used = 0.0f32;
        for (i, ch) in chars.iter().enumerate() {
            if *ch == '\n' {
                row += 1;
                used = 0.0;
                if row >= rows.len() {
                    let rest: String = chars[i + 1..].iter().collect();
                    return if rest.trim().is_empty() {
                        text.to_string()
                    } else {
                        chars[..i].iter().collect()
                    };
                }
                continue;
            }
            let extent = if is_full_width(*ch) {
                Self::FULLWIDTH_EXTENT
            } else {
                Self::HALFWIDTH_EXTENT
            };
            let capacity = rows[row].width() as f32
                / (Self::MIN_EM_RATIO * rows[row].height().max(1) as f32);
            if used > 0.0 && used + extent > capacity * Self::FIT_SLACK {
                row += 1;
                used = 0.0;
                if row >= rows.len() {
                    return chars[..i].iter().collect();
                }
            }
            used += extent;
        }
        text.to_string()
    }

    /// Whether `text` can plausibly be the text drawn in `node_rect`.
    pub fn fits(
        text: &str,
        node_rect: &BoundingBox,
        line_boxes: &[BoundingBox],
        is_full_width: &dyn Fn(char) -> bool,
    ) -> bool {
        Self::visible_prefix(text, node_rect, line_boxes, is_full_width) == text
    }

    /// Convenience wrapper using the default width predicate.
    pub fn fits_default(text: &str, node_rect: &BoundingBox, line_boxes: &[BoundingBox]) -> bool {
        Self::fits(text, node_rect, line_boxes, &Self::is_full_width)
    }
}

// ---------------------------------------------------------------------------
// ScreenTextInk and ScreenTextInkProfile
// ---------------------------------------------------------------------------

/// Pure port of mobile `ScreenTextInk`: sampled-luminance ink decision.
pub struct ScreenTextInk;

impl ScreenTextInk {
    pub const COLUMNS: usize = 8;
    pub const ROWS: usize = 4;
    pub const SPREAD_MIN: i32 = 24;
    pub const DARK_FLOOR: i32 = 16;

    /// True when the luminance sample has contrast (spread >= 24) or is
    /// uniformly near-black (max <= 16). Empty samples read as not drawn.
    pub fn has_ink(luminances: &[i32]) -> bool {
        if luminances.is_empty() {
            return false;
        }
        let min = luminances.iter().copied().min().unwrap_or(0);
        let max = luminances.iter().copied().max().unwrap_or(0);
        max - min >= Self::SPREAD_MIN || max <= Self::DARK_FLOOR
    }
}

/// Pure port of mobile `ScreenTextInkProfile`.
pub struct ScreenTextInkProfile;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LargerRun {
    pub start: usize,
    pub end_exclusive: usize,
    pub scale: f32,
}

impl ScreenTextInkProfile {
    pub const BASELINE_MODE_BUCKET: f32 = 0.05;
    pub const GROW_RATIO: f32 = 1.35;
    pub const RUN_MIN_CHARS: usize = 2;
    pub const SPAN_TRIM: f32 = 0.70;
    pub const MAX_SCALE: f32 = 3.0;

    /// Vertical ink extent of every column of the row (`0` where blank).
    pub fn ink_profile(
        height: i32,
        width: i32,
        is_ink: impl Fn(i32, i32) -> bool,
    ) -> Vec<i32> {
        if height <= 0 || width <= 0 {
            return Vec::new();
        }
        let mut out = vec![0i32; width as usize];
        for x in 0..width {
            let mut top: i32 = -1;
            let mut bottom: i32 = -1;
            for y in 0..height {
                if is_ink(x, y) {
                    if top < 0 {
                        top = y;
                    }
                    bottom = y;
                }
            }
            out[x as usize] = if top < 0 { 0 } else { bottom - top + 1 };
        }
        out
    }

    /// Sustained runs of Japanese characters whose ink exceeds the modal body
    /// size by [`Self::GROW_RATIO`].
    pub fn larger_runs(
        profile: &[i32],
        text: &str,
        advance_of: &dyn Fn(char) -> f32,
        row_height: i32,
    ) -> Vec<LargerRun> {
        let chars: Vec<char> = text.chars().collect();
        if chars.is_empty() || profile.is_empty() || row_height <= 0 {
            return Vec::new();
        }
        let Some(ink_start) = profile.iter().position(|&v| v > 0) else {
            return Vec::new();
        };
        let ink_end = profile
            .iter()
            .rposition(|&v| v > 0)
            .map(|i| i + 1)
            .unwrap_or(ink_start + 1);
        let advances: Vec<f32> = chars.iter().map(|&ch| advance_of(ch)).collect();
        let total_advance: f32 = advances.iter().sum();
        if total_advance <= 0.0 {
            return Vec::new();
        }
        let px_per_advance = (ink_end - ink_start) as f32 / total_advance;

        let mut local = vec![0.0f32; chars.len()];
        let mut cursor = ink_start as f32;
        for (i, advance) in advances.iter().enumerate() {
            let width = *advance * px_per_advance;
            let from = round_to_i32(cursor + width * (1.0 - Self::SPAN_TRIM) * 0.5)
                .clamp(ink_start as i32, ink_end as i32 - 1) as usize;
            let to = round_to_i32(cursor + width * (1.0 + Self::SPAN_TRIM) * 0.5)
                .clamp(from as i32 + 1, ink_end as i32) as usize;
            let best = profile[from..to].iter().copied().max().unwrap_or(0) as f32;
            local[i] = best;
            cursor += width;
        }

        let baseline = Self::modal_peak(&local);
        if baseline <= 0.0 {
            return Vec::new();
        }
        let large: Vec<bool> = chars
            .iter()
            .enumerate()
            .map(|(i, ch)| {
                (*ch as u32) > 0x7F && local[i] > baseline * Self::GROW_RATIO && local[i] > 0.0
            })
            .collect();
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < chars.len() {
            if !large[i] {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < chars.len() && large[j] {
                j += 1;
            }
            if j - i >= Self::RUN_MIN_CHARS {
                let sum: f32 = local[i..j].iter().sum();
                let scale = (sum / (j - i) as f32 / baseline).clamp(1.0, Self::MAX_SCALE);
                out.push(LargerRun {
                    start: i,
                    end_exclusive: j,
                    scale,
                });
            }
            i = j;
        }
        out
    }

    fn modal_peak(local: &[f32]) -> f32 {
        let tallest = local.iter().copied().fold(0.0f32, f32::max);
        if tallest <= 0.0 {
            return 0.0;
        }
        let bucket = tallest * Self::BASELINE_MODE_BUCKET;
        if bucket <= 0.0 {
            return tallest;
        }
        let mut groups: Vec<(i32, Vec<f32>)> = Vec::new();
        for &v in local {
            if v <= 0.0 {
                continue;
            }
            let key = round_to_i32(v / bucket);
            if let Some((_, values)) = groups.iter_mut().find(|(k, _)| *k == key) {
                values.push(v);
            } else {
                groups.push((key, vec![v]));
            }
        }
        let mut best: Option<&Vec<f32>> = None;
        for (_, values) in &groups {
            if best.map(|b| values.len() > b.len()).unwrap_or(true) {
                best = Some(values);
            }
        }
        best.map(|values| values.iter().sum::<f32>() / values.len() as f32)
            .unwrap_or(0.0)
    }

    /// One scale per character of `text`, defaulting to 1.
    pub fn scales(
        profile: &[i32],
        text: &str,
        advance_of: &dyn Fn(char) -> f32,
        row_height: i32,
    ) -> Vec<f32> {
        let mut scales = vec![1.0f32; text.chars().count()];
        for run in Self::larger_runs(profile, text, advance_of, row_height) {
            for scale in scales
                .iter_mut()
                .take(run.end_exclusive)
                .skip(run.start)
            {
                *scale = run.scale;
            }
        }
        scales
    }
}

// ---------------------------------------------------------------------------
// ScreenTextRoute
// ---------------------------------------------------------------------------

/// Default vertical-shape rule (mobile `OcrEngine.isVerticalBox`: height >=
/// width × 1.25).
pub fn is_vertical_box(rect: &BoundingBox) -> bool {
    rect.height() as f32 >= rect.width() as f32 * 1.25
}

/// One capture's augmented box list and routing decisions (mobile
/// `ScreenTextRoute.Routing`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ScreenTextRouteResult {
    pub boxes: Vec<ScreenTextBox>,
    pub recognise: Vec<usize>,
    pub node_at: BTreeMap<usize, usize>,
    pub detected: usize,
    pub node_paid: usize,
    pub recovered: usize,
    pub rows_by_node: BTreeMap<usize, Vec<usize>>,
    pub elided: usize,
}

/// Pure port of mobile `ScreenTextRoute`.
pub struct ScreenTextRoute;

impl ScreenTextRoute {
    /// Route one capture. `is_vertical` and `ink_ok` are host seams (tree
    /// rotation rule and screenshot ink sample); `is_full_width` defaults to
    /// [`ScreenTextPlan::is_full_width`] when passed.
    #[allow(clippy::too_many_arguments)]
    pub fn route<V, I, W>(
        boxes: &[ScreenTextBox],
        nodes: &[ScreenTextNode],
        window: &BoundingBox,
        recognise_boxes: bool,
        is_vertical: V,
        ink_ok: I,
        is_full_width: W,
    ) -> ScreenTextRouteResult
    where
        V: Fn(&BoundingBox) -> bool,
        I: Fn(&ScreenTextNode) -> bool,
        W: Fn(char) -> bool,
    {
        let detected_rects: Vec<BoundingBox> = boxes.iter().map(|b| b.rect.clone()).collect();
        let kept = Self::answering_indices(nodes, &detected_rects, &is_vertical, &is_full_width);
        let elided = nodes
            .iter()
            .filter(|node| {
                !ScreenTextPlan::fits(&node.text, &node.rect, &detected_rects, &is_full_width)
            })
            .count();
        let answering: Vec<ScreenTextNode> =
            kept.iter().map(|&i| nodes[i].clone()).collect();
        let plan = ScreenTextPlan::plan(&detected_rects, &answering, window);
        let recognise = if answering.is_empty() {
            plan.recognise.clone()
        } else if !recognise_boxes {
            Vec::new()
        } else {
            Self::without_overlapping_detections(
                &plan.recognise,
                boxes,
                &plan.node_paid.keys().copied().collect(),
            )
        };

        let recognised_rects: Vec<BoundingBox> = recognise
            .iter()
            .map(|&i| boxes[i].rect.clone())
            .collect();
        let recovered: Vec<usize> = plan
            .recovered
            .iter()
            .copied()
            .filter(|&index| {
                let node = &answering[index];
                ink_ok(node)
                    && recognised_rects
                        .iter()
                        .all(|rect| ScreenTextPlan::overlap_share(&node.rect, rect) <= 0.0)
            })
            .collect();

        let mut augmented: Vec<ScreenTextBox> = boxes.to_vec();
        for &index in &recovered {
            augmented.push(ScreenTextBox::of(answering[index].rect.clone()));
        }

        let mut node_at: BTreeMap<usize, usize> = BTreeMap::new();
        let mut installed: BTreeSet<usize> = BTreeSet::new();
        let mut rows_by_node: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (&box_index, &node_index) in &plan.node_paid {
            if installed.insert(node_index) {
                node_at.insert(box_index, kept[node_index]);
            }
            rows_by_node
                .entry(kept[node_index])
                .or_default()
                .push(box_index);
        }
        let first_recovered = boxes.len();
        for (k, &node_index) in recovered.iter().enumerate() {
            let page = first_recovered + k;
            node_at.insert(page, kept[node_index]);
            rows_by_node.insert(kept[node_index], vec![page]);
        }

        ScreenTextRouteResult {
            boxes: augmented,
            recognise,
            node_at,
            detected: boxes.len(),
            node_paid: plan.node_paid.len(),
            recovered: recovered.len(),
            rows_by_node,
            elided,
        }
    }

    fn without_overlapping_detections(
        recognise: &[usize],
        boxes: &[ScreenTextBox],
        paid: &BTreeSet<usize>,
    ) -> Vec<usize> {
        if recognise.len() < 2 && paid.is_empty() {
            return recognise.to_vec();
        }
        let paid_rects: Vec<&BoundingBox> = paid.iter().map(|&i| &boxes[i].rect).collect();
        let mut kept: Vec<usize> = Vec::with_capacity(recognise.len());
        for &index in recognise {
            let rect = &boxes[index].rect;
            let paid_clash = paid_rects
                .iter()
                .any(|other| Self::overlap_share_of_either(rect, other) >= 0.5);
            if paid_clash {
                continue;
            }
            let clash = kept
                .iter()
                .position(|&it| Self::overlap_share_of_either(rect, &boxes[it].rect) >= 0.5);
            match clash {
                None => kept.push(index),
                Some(slot) => {
                    let existing = &boxes[kept[slot]].rect;
                    if Self::area_of(rect) < Self::area_of(existing) {
                        kept[slot] = index;
                    }
                }
            }
        }
        kept
    }

    fn overlap_share_of_either(a: &BoundingBox, b: &BoundingBox) -> f32 {
        ScreenTextPlan::overlap_share(a, b).max(ScreenTextPlan::overlap_share(b, a))
    }

    fn area_of(rect: &BoundingBox) -> i64 {
        rect.width() as i64 * rect.height() as i64
    }

    /// Indices into `nodes` that may answer at all (not vertical, no vertical
    /// rows, not elided — or elided with no box inside to hand to OCR).
    pub fn answering_indices<V, W>(
        nodes: &[ScreenTextNode],
        boxes: &[BoundingBox],
        is_vertical: V,
        is_full_width: W,
    ) -> Vec<usize>
    where
        V: Fn(&BoundingBox) -> bool,
        W: Fn(char) -> bool,
    {
        if nodes.is_empty() {
            return Vec::new();
        }
        nodes
            .iter()
            .enumerate()
            .filter_map(|(i, node)| {
                let rows = ScreenTextPlan::visual_rows(&node.rect, boxes);
                let ok = !is_vertical(&node.rect)
                    && !rows.iter().any(|row| is_vertical(row))
                    && (ScreenTextPlan::fits(&node.text, &node.rect, boxes, &is_full_width)
                        || rows.is_empty());
                ok.then_some(i)
            })
            .collect()
    }

    /// Positional char boxes for a node line, with every whitespace character
    /// represented by a zero-width box collapsed onto its neighbour's edge
    /// (never at the origin).
    #[allow(clippy::too_many_arguments)]
    pub fn char_boxes(
        text: &str,
        node_rect: &BoundingBox,
        boxes: &[BoundingBox],
        is_full_width: Option<&dyn Fn(char) -> bool>,
        advance_of: Option<&dyn Fn(char) -> f32>,
        line_ranges: Option<&[Range<usize>]>,
        ink_height_of: Option<&dyn Fn(&str) -> f32>,
        char_scales: Option<&[f32]>,
    ) -> Vec<BoundingBox> {
        let at = ScreenTextPlan::char_boxes_at_full(
            text,
            node_rect,
            boxes,
            is_full_width,
            advance_of,
            line_ranges,
            ink_height_of,
            char_scales,
        );
        let mut out: Vec<Option<BoundingBox>> = at.clone();
        // Forward: gap takes the trailing edge of the previous character.
        let mut anchor: Option<BoundingBox> = None;
        for i in 0..at.len() {
            if let Some(b) = &at[i] {
                anchor = Some(b.clone());
                continue;
            }
            if let Some(a) = &anchor {
                out[i] = Some(BoundingBox::from_ltrb(
                    a.right(),
                    a.top(),
                    a.right(),
                    a.bottom(),
                ));
            }
        }
        // Backward: leading gaps take the leading edge of the next char.
        let mut anchor: Option<BoundingBox> = None;
        for i in (0..at.len()).rev() {
            if let Some(b) = &at[i] {
                anchor = Some(b.clone());
                continue;
            }
            if out[i].is_none() {
                if let Some(a) = &anchor {
                    out[i] = Some(BoundingBox::from_ltrb(
                        a.left(),
                        a.top(),
                        a.left(),
                        a.bottom(),
                    ));
                }
            }
        }
        // All whitespace (or no room): collapse at the node's left edge.
        out.into_iter()
            .map(|b| {
                b.unwrap_or_else(|| {
                    BoundingBox::from_ltrb(
                        node_rect.left(),
                        node_rect.top(),
                        node_rect.left(),
                        node_rect.bottom(),
                    )
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(l: i32, t: i32, r: i32, b: i32) -> BoundingBox {
        BoundingBox::from_ltrb(l, t, r, b)
    }

    fn node(text: &str, l: i32, t: i32, r: i32, b: i32) -> ScreenTextNode {
        ScreenTextNode::new(text, rect(l, t, r, b))
    }

    fn default_route(
        boxes: &[ScreenTextBox],
        nodes: &[ScreenTextNode],
        recognise: bool,
        ink_ok: impl Fn(&ScreenTextNode) -> bool,
    ) -> ScreenTextRouteResult {
        ScreenTextRoute::route(
            boxes,
            nodes,
            &rect(0, 0, 1080, 1920),
            recognise,
            is_vertical_box,
            ink_ok,
            ScreenTextPlan::is_full_width,
        )
    }

    // ── ScreenTextPlan routing ─────────────────────────────────────────────

    #[test]
    fn a_box_whose_centre_is_inside_the_node_is_paid_for() {
        let boxes = vec![rect(110, 110, 190, 130)];
        let nodes = vec![node("吾輩", 100, 100, 200, 140)];
        let routing = ScreenTextPlan::plan(&boxes, &nodes, &rect(0, 0, 1080, 1920));
        assert_eq!(routing.node_paid.get(&0), Some(&0));
        assert!(routing.recognise.is_empty());
        assert!(routing.recovered.is_empty());
    }

    #[test]
    fn half_open_centre_boundaries_match_android_rect() {
        let window = rect(0, 0, 1080, 1920);
        let nodes = vec![node("猫", 100, 100, 200, 140)];
        // centre on left/top edges: inside
        let on_left = ScreenTextPlan::plan(&[rect(50, 110, 150, 130)], &nodes, &window);
        assert_eq!(on_left.node_paid.get(&0), Some(&0));
        let on_top = ScreenTextPlan::plan(&[rect(110, 60, 190, 140)], &nodes, &window);
        assert_eq!(on_top.node_paid.get(&0), Some(&0));
        // centre on right/bottom edges: outside -> recognise + recovered
        let on_right = ScreenTextPlan::plan(&[rect(150, 110, 250, 130)], &nodes, &window);
        assert!(on_right.node_paid.is_empty());
        assert_eq!(on_right.recognise, vec![0]);
        assert_eq!(on_right.recovered, vec![0]);
        let on_bottom = ScreenTextPlan::plan(&[rect(110, 120, 190, 200)], &nodes, &window);
        assert_eq!(on_bottom.recognise, vec![0]);
    }

    #[test]
    fn a_box_straddling_the_node_edge_goes_to_recognition() {
        let routing = ScreenTextPlan::plan(
            &[rect(20, 110, 120, 130)],
            &[node("猫", 100, 100, 200, 140)],
            &rect(0, 0, 1080, 1920),
        );
        assert!(routing.node_paid.is_empty());
        assert_eq!(routing.recognise, vec![0]);
    }

    #[test]
    fn smallest_node_wins_and_equal_areas_tie_to_the_first() {
        let window = rect(0, 0, 1080, 1920);
        let routing = ScreenTextPlan::plan(
            &[rect(120, 10, 180, 30)],
            &[node("outer", 0, 0, 300, 40), node("inner", 100, 0, 200, 40)],
            &window,
        );
        assert_eq!(routing.node_paid.get(&0), Some(&1));
        let routing = ScreenTextPlan::plan(
            &[rect(110, 10, 190, 30)],
            &[node("first", 100, 0, 200, 40), node("second", 100, 0, 200, 40)],
            &window,
        );
        assert_eq!(routing.node_paid.get(&0), Some(&0));
    }

    #[test]
    fn recovered_and_recognised_split_with_window_and_degenerate_guards() {
        let window = rect(0, 0, 1080, 1920);
        let routing = ScreenTextPlan::plan(
            &[
                rect(10, 10, 90, 30),
                rect(150, 10, 170, 30),
                rect(210, 10, 290, 30),
            ],
            &[
                node("paid", 0, 0, 100, 40),
                node("over", 200, 0, 300, 40),
                node("missed", 400, 0, 500, 40),
            ],
            &window,
        );
        assert_eq!(routing.node_paid.get(&0), Some(&0));
        assert_eq!(routing.node_paid.len(), 2);
        assert_eq!(routing.recognise, vec![1]);
        assert_eq!(routing.recovered, vec![2]);

        // Offscreen node/box: node ignored, box still recognises.
        let routing = ScreenTextPlan::plan(
            &[rect(2000, 2000, 2100, 2030)],
            &[node("offscreen", 2000, 2000, 2100, 2040)],
            &window,
        );
        assert!(routing.node_paid.is_empty());
        assert_eq!(routing.recognise, vec![0]);
        assert!(routing.recovered.is_empty());

        // Straddling window edge still answers (intersection, not containment).
        let routing = ScreenTextPlan::plan(
            &[rect(10, 10, 90, 30)],
            &[node("clipped", 0, -400, 300, 40)],
            &window,
        );
        assert_eq!(routing.node_paid.get(&0), Some(&0));

        // Degenerate / empty nodes cannot answer.
        let routing = ScreenTextPlan::plan(
            &[rect(10, 10, 90, 30)],
            &[node("collapsed", 50, 10, 50, 30), node("flat", 10, 20, 90, 20), node("", 0, 0, 100, 40)],
            &window,
        );
        assert!(routing.node_paid.is_empty());
        assert_eq!(routing.recognise, vec![0]);
        assert!(routing.recovered.is_empty());
    }

    // ── ScreenTextPlan char geometry ───────────────────────────────────────

    #[test]
    fn visual_rows_are_inside_sorted_and_clipped() {
        assert_eq!(
            ScreenTextPlan::visual_rows(
                &rect(0, 0, 300, 90),
                &[rect(0, 60, 300, 90), rect(400, 50, 500, 80), rect(0, 0, 300, 30), rect(0, 30, 300, 60)]
            ),
            vec![rect(0, 0, 300, 30), rect(0, 30, 300, 60), rect(0, 60, 300, 90)]
        );
        assert!(ScreenTextPlan::visual_rows(&rect(0, 0, 300, 40), &[]).is_empty());
    }

    #[test]
    fn paragraph_rows_account_for_every_character_once() {
        let text = "あいうえおかきくけ";
        let rows = [rect(0, 0, 300, 30), rect(0, 30, 300, 60), rect(0, 60, 300, 90)];
        let by_char = ScreenTextPlan::char_boxes_at(text, &rect(0, 0, 300, 90), &rows);
        assert_eq!(by_char.len(), text.chars().count());
        assert_eq!(
            ScreenTextPlan::char_boxes(text, &rect(0, 0, 300, 90), &rows),
            vec![
                rect(0, 0, 100, 30), rect(100, 0, 200, 30), rect(200, 0, 300, 30),
                rect(0, 30, 100, 60), rect(100, 30, 200, 60), rect(200, 30, 300, 60),
                rect(0, 60, 100, 90), rect(100, 60, 200, 90), rect(200, 60, 300, 90),
            ]
        );
    }

    #[test]
    fn newline_forces_a_break_independently_of_the_proportional_split() {
        let text = "あ\n\n\nい";
        let rows = [rect(0, 0, 300, 30), rect(0, 30, 300, 60), rect(0, 60, 300, 90)];
        assert_eq!(
            ScreenTextPlan::char_boxes(text, &rect(0, 0, 300, 90), &rows),
            vec![rect(0, 0, 300, 30), rect(0, 60, 300, 90)]
        );
        let at = ScreenTextPlan::char_boxes_at(text, &rect(0, 0, 300, 90), &rows);
        assert!(at[0].is_some() && at[1].is_none() && at[2].is_none() && at[3].is_none() && at[4].is_some());
    }

    #[test]
    fn mixed_fullwidth_and_halfwidth_halves_the_ascii_advance() {
        assert_eq!(
            ScreenTextPlan::char_boxes("日本A", &rect(0, 0, 300, 40), &[]),
            vec![rect(0, 0, 120, 40), rect(120, 0, 240, 40), rect(240, 0, 300, 40)]
        );
        let at = ScreenTextPlan::char_boxes_at("日　本", &rect(0, 0, 300, 40), &[]);
        assert_eq!(at, vec![Some(rect(0, 0, 100, 40)), None, Some(rect(200, 0, 300, 40))]);
    }

    #[test]
    fn custom_width_predicate_is_honoured() {
        let all_full = |_ch: char| true;
        assert_eq!(
            ScreenTextPlan::char_boxes_at_full(
                "日 本",
                &rect(0, 0, 300, 40),
                &[],
                Some(&all_full),
                None,
                None,
                None,
                None,
            )
            .into_iter()
            .flatten()
            .collect::<Vec<_>>(),
            vec![rect(0, 0, 100, 40), rect(200, 0, 300, 40)]
        );
    }

    #[test]
    fn degenerate_and_whitespace_only_inputs_return_aligned_nulls_or_empty() {
        assert!(ScreenTextPlan::char_boxes("", &rect(0, 0, 300, 40), &[]).is_empty());
        assert!(ScreenTextPlan::char_boxes("あ", &rect(10, 10, 10, 40), &[]).is_empty());
        assert!(ScreenTextPlan::char_boxes("あ", &rect(10, 10, 100, 10), &[]).is_empty());
        assert_eq!(
            ScreenTextPlan::char_boxes_at("あ", &rect(10, 10, 10, 40), &[]),
            vec![None]
        );
        assert!(ScreenTextPlan::char_boxes("\n\n\n", &rect(0, 0, 300, 90), &[]).is_empty());
        assert!(ScreenTextPlan::char_boxes("   ", &rect(0, 0, 300, 40), &[]).is_empty());
        assert_eq!(
            ScreenTextPlan::char_boxes_at("   ", &rect(0, 0, 300, 40), &[]),
            vec![None, None, None]
        );
    }

    #[test]
    fn measured_boxes_use_the_measured_fit_and_platform_line_ranges() {
        // Same fixture as ScreenTextRouteTest.theInkHeightReachesTheCharBoxesThroughTheRoute.
        let row = rect(6, 543, 298, 583); // 292 x 40
        let native_ink = row.height() as f32 * 0.809;
        let advance = |_ch: char| 100.0 / 9.0;
        let ink = |_text: &str| native_ink;
        let boxes = ScreenTextRoute::char_boxes(
            "All words",
            &row,
            &[row.clone()],
            None,
            Some(&advance),
            None,
            Some(&ink),
            None,
        );
        let step = boxes[1].left() - boxes[0].left();
        let expected = (100.0 / 9.0) * (row.height() as f32 / native_ink);
        assert!((step as f32 - expected).abs() < 0.6, "step={step}, expected={expected}");
    }

    #[test]
    fn measured_scale_respects_ink_height_as_the_binding_axis() {
        let node_rect = rect(0, 0, 400, 120);
        let rows = vec![rect(0, 0, 400, 60), rect(0, 60, 400, 120)];
        let text = "吾輩は猫である名前はまだ無い";
        let char_count = text.chars().count();
        let native_ink = 60.0f32 * 0.9;
        let half = char_count / 2;
        let lines = vec![0..half, half..char_count];
        let fit = 60.0 / native_ink;
        let boxes = ScreenTextRoute::char_boxes(
            text,
            &node_rect,
            &rows,
            None,
            Some(&|_ch| 20.0),
            Some(&lines),
            Some(&|_| native_ink),
            None,
        );
        assert_eq!(boxes.len(), char_count);
        let step = (boxes[1].left() - boxes[0].left()) as f32;
        assert!((step - 20.0 * fit).abs() < 0.6, "step={step} expected={}", 20.0 * fit);
        for i in 1..boxes.len() {
            if boxes[i].top() != boxes[i - 1].top() {
                continue;
            }
            assert!(boxes[i].left() >= boxes[i - 1].right());
        }
    }

    #[test]
    fn elided_notification_does_not_fit_and_normal_lines_do() {
        let row = rect(0, 0, 1000, 60);
        assert!(ScreenTextPlan::fits_default("吾輩は猫である名前はまだ無い所で", &row, &[row.clone()]));
        let row1 = rect(0, 0, 1000, 70);
        let row2 = rect(0, 80, 1000, 150);
        let notification = "新しいメッセージがあります。".repeat(40);
        assert!(!ScreenTextPlan::fits_default(&notification, &rect(0, 0, 1000, 150), &[row1, row2]));
        assert!(ScreenTextPlan::fits_default(&"a".repeat(30), &row, &[row.clone()]));
        assert!(!ScreenTextPlan::fits_default(&"あ".repeat(60), &row, &[row.clone()]));
        assert!(!ScreenTextPlan::fits_default("あ\nい\nう", &row, &[row.clone()]));
        assert!(ScreenTextPlan::fits_default("あい\n", &row, &[row.clone()]));
    }

    #[test]
    fn well_formed_is_identity_for_rust_strings() {
        for text in ["", "abc", "吾輩は猫である", "😀 絵文字"] {
            assert_eq!(ScreenTextPlan::well_formed(text), text);
        }
    }

    // ── ScreenTextInk / InkProfile ─────────────────────────────────────────

    fn profile_row(heights: &[i32], advance: usize) -> Vec<i32> {
        let mut out = Vec::new();
        for &h in heights {
            out.push(0);
            for _ in 0..(advance - 2) {
                out.push(h);
            }
            out.push(0);
        }
        out
    }

    #[test]
    fn flat_background_is_not_drawn_but_text_and_black_surfaces_are() {
        assert!(!ScreenTextInk::has_ink(&[255; 32]));
        assert!(!ScreenTextInk::has_ink(&[128; 32]));
        let mut inked = [255; 32];
        inked[0] = 20;
        assert!(ScreenTextInk::has_ink(&inked));
        assert!(ScreenTextInk::has_ink(&[0; 32]));
        assert!(ScreenTextInk::has_ink(&[16; 32]));
        assert!(!ScreenTextInk::has_ink(&[18; 32]));
        assert!(!ScreenTextInk::has_ink(&[]));
        assert!(ScreenTextInk::has_ink(&[0]));
        assert!(!ScreenTextInk::has_ink(&[255]));
        assert!(!ScreenTextInk::has_ink(&[200]));
        // Threshold exactly.
        let mut just_under = [255; 32];
        just_under[0] = 255 - ScreenTextInk::SPREAD_MIN + 1;
        assert!(!ScreenTextInk::has_ink(&just_under));
        let mut exactly = [255; 32];
        exactly[0] = 255 - ScreenTextInk::SPREAD_MIN;
        assert!(ScreenTextInk::has_ink(&exactly));
        assert_eq!(ScreenTextInk::COLUMNS * ScreenTextInk::ROWS, 32);
    }

    #[test]
    fn ink_profile_measures_vertical_ink_extents() {
        let ink = [(0, 2), (0, 3), (0, 4), (0, 5), (1, 0)];
        let profile = ScreenTextInkProfile::ink_profile(8, 3, |x, y| ink.contains(&(x, y)));
        assert_eq!(profile, vec![4, 1, 0]);
    }

    #[test]
    fn uniform_rows_and_latin_ascenders_produce_no_larger_runs() {
        let full = |_ch: char| 20.0f32;
        let profile = profile_row(&[40; 10], 20);
        assert!(ScreenTextInkProfile::larger_runs(&profile, &"あ".repeat(10), &full, 40).is_empty());

        let latin = profile_row(&[25, 25, 40, 25, 25, 25, 16, 25, 25, 25, 40, 8, 8], 16);
        assert!(ScreenTextInkProfile::larger_runs(&latin, "abcdefghijklm", &full, 40).is_empty());

        let kana = profile_row(&[48, 48, 40, 40, 47], 24);
        assert!(ScreenTextInkProfile::larger_runs(&kana, "板目いため", &full, 50).is_empty());

        assert!(ScreenTextInkProfile::larger_runs(&[], "あいう", &full, 40).is_empty());
        assert!(ScreenTextInkProfile::larger_runs(&vec![0; 60], "あいう", &full, 40).is_empty());
    }

    #[test]
    fn short_large_headword_reads_as_a_run_and_flattens_to_scales() {
        let full = |_ch: char| 20.0f32;
        // 外為:がいためrare -> 2 headword at 50, colon 30, 4 reading at 33,
        // rare at 20/14.
        let profile = profile_row(&[50, 50, 30, 33, 33, 33, 33, 20, 14, 14, 14], 20);
        let runs =
            ScreenTextInkProfile::larger_runs(&profile, "外為:がいためrare", &full, 52);
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].start, 0);
        assert_eq!(runs[0].end_exclusive, 2);
        assert!(runs[0].scale >= 1.35 && runs[0].scale <= 1.8, "scale={}", runs[0].scale);

        let profile = profile_row(&[30, 30, 30, 30, 30, 30, 45, 45, 45], 20);
        let scales = ScreenTextInkProfile::scales(&profile, "あいうえおかきくけ", &full, 40);
        assert_eq!(scales.len(), 9);
        for s in &scales[..6] {
            assert_eq!(*s, 1.0);
        }
        assert!(scales[6] > 1.35);
        assert_eq!(scales[8], scales[6]);
    }

    #[test]
    fn single_tall_char_and_majority_large_row_do_not_create_runs() {
        let full = |_ch: char| 20.0f32;
        let single = profile_row(&[30, 30, 30, 48, 30, 30, 30, 30, 30], 20);
        assert!(ScreenTextInkProfile::larger_runs(&single, "あいう漢えおかきく", &full, 40).is_empty());
        let majority = profile_row(&[50, 50, 50, 50, 50, 50, 50, 50, 50, 30], 20);
        assert!(ScreenTextInkProfile::larger_runs(&majority, &"あ".repeat(10), &full, 50).is_empty());
    }

    #[test]
    fn runs_are_anchored_to_the_ink_span_and_respect_advances() {
        let full = |_ch: char| 20.0f32;
        let mut padded = vec![0; 40];
        padded.extend(profile_row(&[50, 50, 30, 30, 30, 30], 20));
        padded.extend(vec![0; 40]);
        let runs = ScreenTextInkProfile::larger_runs(&padded, "あいうえおか", &full, 50);
        assert_eq!(runs.len(), 1);
        assert_eq!((runs[0].start, runs[0].end_exclusive), (0, 2));

        let advance = |ch: char| if ch as u32 > 0x7F { 20.0 } else { 10.0 };
        let profile = profile_row(&[50, 50, 30, 30, 30, 30], 20);
        let runs = ScreenTextInkProfile::larger_runs(&profile, "板目rare", &advance, 50);
        assert_eq!(runs.len(), 1);
        assert_eq!((runs[0].start, runs[0].end_exclusive), (0, 2));

        // Four consecutive tall Latin letters are never enlarged.
        let latin = profile_row(&[25, 25, 25, 25, 40, 40, 40, 40, 25, 25, 25, 25], 16);
        assert!(ScreenTextInkProfile::larger_runs(&latin, "aaaaJOINbbbb", &full, 40).is_empty());
    }

    // ── ScreenTextRoute ────────────────────────────────────────────────────

    #[test]
    fn no_nodes_recognises_every_box_in_order() {
        let boxes = vec![
            ScreenTextBox::of(rect(10, 0, 100, 30)),
            ScreenTextBox::of(rect(10, 30, 100, 60)),
            ScreenTextBox::of(rect(2000, 100, 2100, 130)),
        ];
        let plan = default_route(&boxes, &[], true, |_| true);
        assert_eq!(plan.boxes, boxes);
        assert_eq!(plan.recognise, vec![0, 1, 2]);
        assert!(plan.node_at.is_empty());
        assert_eq!((plan.detected, plan.node_paid, plan.recovered), (3, 0, 0));
        // nodes mode with no tree still recognises everything.
        let plan = default_route(&boxes, &[], false, |_| true);
        assert_eq!(plan.recognise, vec![0, 1, 2]);
    }

    #[test]
    fn one_node_paying_for_three_boxes_becomes_one_line() {
        let boxes = vec![
            ScreenTextBox::of(rect(0, 0, 300, 30)),
            ScreenTextBox::of(rect(0, 30, 300, 60)),
            ScreenTextBox::of(rect(0, 60, 300, 90)),
        ];
        let nodes = vec![node("三行", 0, 0, 320, 90)];
        let plan = default_route(&boxes, &nodes, true, |_| true);
        assert_eq!(plan.node_at.len(), 1);
        assert_eq!(plan.node_at.get(&0), Some(&0));
        assert_eq!(plan.node_paid, 3);
        assert!(plan.recognise.is_empty());
        assert_eq!(plan.boxes.len(), 3);
        assert_eq!(plan.rows_by_node.get(&0), Some(&vec![0, 1, 2]));
    }

    #[test]
    fn recovered_nodes_are_appended_and_ink_filtered() {
        let boxes = vec![
            ScreenTextBox::of(rect(10, 0, 100, 30)),
            ScreenTextBox::of(rect(10, 30, 100, 60)),
        ];
        let nodes = vec![node("余白", 400, 0, 500, 30)];
        let plan = default_route(&boxes, &nodes, true, |_| true);
        assert_eq!(plan.detected, 2);
        assert_eq!(plan.boxes.len(), 3);
        assert_eq!(plan.boxes[2], ScreenTextBox::of(rect(400, 0, 500, 30)));
        assert_eq!(plan.node_at.get(&2), Some(&0));
        assert_eq!(plan.recovered, 1);
        assert_eq!(plan.rows_by_node.get(&0), Some(&vec![2]));
        // No ink: recovered node dropped and nothing else changes.
        let plan = default_route(&boxes, &nodes, true, |_| false);
        assert_eq!(plan.recovered, 0);
        assert_eq!(plan.boxes, boxes);
        assert_eq!(plan.recognise, vec![0, 1]);
    }

    #[test]
    fn recovered_node_overlapping_a_recognised_box_yields_to_ocr() {
        let boxes = vec![ScreenTextBox::of(rect(100, 0, 400, 60))];
        let nodes = vec![node("あああ", 300, 0, 600, 60)];
        let plan = default_route(&boxes, &nodes, true, |_| true);
        assert_eq!(plan.recognise, vec![0]);
        assert!(plan.node_at.is_empty());
        assert_eq!(plan.recovered, 0);
    }

    #[test]
    fn paid_box_is_never_recovered_over_and_duplicate_detections_resolve() {
        let boxes = vec![
            ScreenTextBox::of(rect(0, 0, 400, 60)),
            ScreenTextBox::of(rect(10, 5, 410, 65)),
        ];
        let nodes = vec![node("新しいメッセージ", 0, 0, 400, 60)];
        let plan = default_route(&boxes, &nodes, true, |_| true);
        assert!(plan.recognise.is_empty());
        assert_eq!(plan.node_at.get(&0), Some(&0));
        // Two uncovered boxes overlapping mostly keep the smaller one.
        let line = ScreenTextBox::of(rect(40, 20, 400, 60));
        let block = ScreenTextBox::of(rect(0, 0, 420, 120));
        let plan = default_route(&[block, line], &[], true, |_| true);
        assert_eq!(plan.recognise, vec![0, 1]); // no nodes: pre-#106 pipeline
        let plan = default_route(
            &[
                ScreenTextBox::of(rect(0, 0, 420, 120)),
                ScreenTextBox::of(rect(40, 20, 400, 60)),
            ],
            &[node("新しい", 40, 20, 400, 60)],
            true,
            |_| true,
        );
        assert!(plan.recognise.is_empty());
        assert_eq!(plan.node_at.get(&1), Some(&0));
    }

    #[test]
    fn vertical_nodes_do_not_answer_and_elided_nodes_only_answer_without_a_box() {
        let boxes = vec![ScreenTextBox::of(rect(10, 0, 100, 30))];
        let plan = default_route(&boxes, &[node("", 0, 0, 100, 40)], true, |_| true);
        assert!(plan.node_at.is_empty());

        let tall = vec![ScreenTextBox::of(rect(0, 0, 40, 300))];
        let plan = default_route(&tall, &[node("縦書き", 0, 0, 40, 300)], true, |_| true);
        assert!(plan.node_at.is_empty());
        assert_eq!(plan.recognise, vec![0]);

        let row = ScreenTextBox::of(rect(0, 0, 1000, 150));
        let elided_node = node(&"新しいメッセージがあります。".repeat(40), 0, 0, 1000, 150);
        let plan = default_route(&[row], &[elided_node.clone()], true, |_| true);
        assert_eq!(plan.recognise, vec![0]);
        assert!(plan.node_at.is_empty());
        assert_eq!(plan.node_paid, 0);
        assert_eq!(plan.elided, 1);
        // No box inside: elided node still answers (nothing else could).
        let plan = default_route(&[], &[elided_node], true, |_| true);
        assert_eq!(plan.node_at.get(&0), Some(&0));
        assert_eq!(plan.elided, 1);
    }

    #[test]
    fn nodes_mode_drops_uncovered_boxes_and_keeps_nodes() {
        let boxes = vec![
            ScreenTextBox::of(rect(10, 0, 100, 30)),
            ScreenTextBox::of(rect(400, 0, 500, 30)),
        ];
        let nodes = vec![node("本文", 0, 0, 200, 40), node("余白", 700, 0, 800, 40)];
        let plan = default_route(&boxes, &nodes, false, |_| true);
        assert!(plan.recognise.is_empty());
        assert_eq!(plan.node_at.get(&0), Some(&0));
        assert_eq!(plan.node_at.get(&2), Some(&1));
        assert_eq!(plan.recovered, 1);
    }

    #[test]
    fn vertical_filtered_node_keeps_caller_index_space() {
        let boxes = vec![
            ScreenTextBox::of(rect(0, 0, 40, 300)),
            ScreenTextBox::of(rect(700, 0, 800, 30)),
        ];
        let nodes = vec![
            node("縦書き", 0, 0, 40, 300),
            node("余白", 400, 600, 500, 640),
        ];
        let plan = default_route(&boxes, &nodes, true, |_| true);
        assert_eq!(plan.node_at.get(&2), Some(&1));
        assert_eq!(plan.boxes[2], ScreenTextBox::of(rect(400, 600, 500, 640)));
        assert_eq!(plan.recognise, vec![0, 1]);
    }

    #[test]
    fn char_boxes_collapse_whitespace_onto_neighbours_not_the_origin() {
        let boxes = ScreenTextRoute::char_boxes(
            "日本",
            &rect(100, 200, 400, 240),
            &[],
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(boxes.len(), 2);
        let spaced = ScreenTextRoute::char_boxes(
            "日 本",
            &rect(100, 200, 400, 240),
            &[],
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(spaced.len(), 3);
        assert_eq!(spaced[1].width(), 0);
        assert_eq!(spaced[1].top(), spaced[0].top());
        assert_eq!(spaced[1].bottom(), spaced[0].bottom());
        assert!(spaced[1].left() >= 100 && spaced[1].right() <= 400);
        let leading = ScreenTextRoute::char_boxes(" 猫", &rect(0, 0, 200, 40), &[], None, None, None, None, None);
        assert_eq!(leading[0].width(), 0);
        assert_eq!(leading[0].left(), leading[1].left());
        let trailing = ScreenTextRoute::char_boxes("猫 ", &rect(0, 0, 200, 40), &[], None, None, None, None, None);
        assert_eq!(trailing[1].width(), 0);
        assert_eq!(trailing[1].left(), trailing[0].right());
    }

    #[test]
    fn char_boxes_clip_rows_to_the_node_and_stay_aligned_when_degenerate() {
        let boxes = ScreenTextRoute::char_boxes(
            "あい",
            &rect(100, 100, 300, 140),
            &[rect(60, 110, 340, 130)],
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(boxes.len(), 2);
        for b in &boxes {
            assert!(b.left() >= 100 && b.top() >= 100 && b.right() <= 300 && b.bottom() <= 140);
        }
        let degenerate = ScreenTextRoute::char_boxes(
            "あい",
            &rect(10, 10, 10, 40),
            &[],
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(degenerate.len(), 2);
        assert!(degenerate.iter().all(|b| b.width() == 0));
    }
}
