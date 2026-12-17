//! Image-share placement, re-fit transform, rotation and EXIF math.
//!
//! Pure port of mobile `ImageShareInput.kt` (`ImageShareFit`, `ExifOrientation`)
//! and `ImageRotation.kt`, kept free of Android types so both apps and the host
//! tests share the same arithmetic.

use serde::{Deserialize, Serialize};

/// Kotlin `roundToInt()` (ties toward positive infinity, like Java
/// `Math.round`), used by the re-fit mapping and display geometry.
pub fn round_to_i32(value: f32) -> i32 {
    (value + 0.5).floor() as i32
}

/// Fit-centre placement, in the target bitmap's pixel space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Placement {
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
}

/// The mapping from one composite's pixel space into the next's when the
/// container changed size and the OCR run was kept (`#78`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Refit {
    pub scale_x: f32,
    pub scale_y: f32,
    pub offset_x: f32,
    pub offset_y: f32,
}

impl Refit {
    pub fn x(&self, value: i32) -> i32 {
        round_to_i32(self.offset_x + value as f32 * self.scale_x)
    }

    pub fn y(&self, value: i32) -> i32 {
        round_to_i32(self.offset_y + value as f32 * self.scale_y)
    }

    /// Float variant used for quad corners (`JpDictQuad.refitted`).
    pub fn fx(&self, value: f32) -> f32 {
        self.offset_x + value * self.scale_x
    }

    pub fn fy(&self, value: f32) -> f32 {
        self.offset_y + value * self.scale_y
    }

    /// Nothing to do: the container did not change size, so neither do boxes.
    pub fn is_identity(&self) -> bool {
        self.scale_x == 1.0
            && self.scale_y == 1.0
            && self.offset_x == 0.0
            && self.offset_y == 0.0
    }
}

/// Port of mobile `ImageShareFit`.
pub struct ImageShareFit;

impl ImageShareFit {
    /// Largest power-of-two sample size that keeps the decoded image's longest
    /// side under roughly twice `max_side`.
    pub fn sample_size(width: i32, height: i32, max_side: i32) -> i32 {
        if width <= 0 || height <= 0 || max_side <= 0 {
            return 1;
        }
        let mut sample = 1;
        let mut longest = width.max(height);
        while longest / 2 >= max_side {
            sample *= 2;
            longest /= 2;
        }
        sample
    }

    /// Scale `src_w` × `src_h` to fit inside `target_w` × `target_h`
    /// preserving aspect ratio, and centre it.
    pub fn fit_center(src_w: i32, src_h: i32, target_w: i32, target_h: i32) -> Placement {
        if src_w <= 0 || src_h <= 0 || target_w <= 0 || target_h <= 0 {
            return Placement {
                left: 0,
                top: 0,
                width: target_w.max(0),
                height: target_h.max(0),
            };
        }
        let scale = (target_w as f32 / src_w as f32).min(target_h as f32 / src_h as f32);
        let width = ((src_w as f32 * scale) as i32).max(1);
        let height = ((src_h as f32 * scale) as i32).max(1);
        Placement {
            left: (target_w - width) / 2,
            top: (target_h - height) / 2,
            width,
            height,
        }
    }

    /// The transform that carries a pixel of the picture from the previous
    /// composite to the next. An axis with a zero-extent placement on either
    /// side is identity on that axis (no scale, no offset).
    pub fn refit(before: &Placement, after: &Placement) -> Refit {
        let known_x = before.width > 0 && after.width > 0;
        let known_y = before.height > 0 && after.height > 0;
        let scale_x = if known_x {
            after.width as f32 / before.width as f32
        } else {
            1.0
        };
        let scale_y = if known_y {
            after.height as f32 / before.height as f32
        } else {
            1.0
        };
        Refit {
            scale_x,
            scale_y,
            offset_x: if known_x {
                after.left as f32 - before.left as f32 * scale_x
            } else {
                0.0
            },
            offset_y: if known_y {
                after.top as f32 - before.top as f32 * scale_y
            } else {
                0.0
            },
        }
    }
}

/// Port of mobile `ImageRotation`.
pub struct ImageRotation;

impl ImageRotation {
    fn normalise(turns: i32) -> i32 {
        ((turns % 4) + 4) % 4
    }

    /// Quarter turns clockwise after a press, cumulative and wrapped to 0..3.
    pub fn turn(current_turns: i32, clockwise: bool) -> i32 {
        (Self::normalise(current_turns) + if clockwise { 1 } else { 3 }) % 4
    }

    /// Clockwise degrees for a bitmap matrix carrying `turns` quarter turns.
    pub fn degrees(turns: i32) -> f32 {
        90.0 * Self::normalise(turns) as f32
    }

    /// Width/height of the image after `turns`: a quarter turn swaps them.
    pub fn rotated_size(width: i32, height: i32, turns: i32) -> (i32, i32) {
        if Self::normalise(turns) % 2 == 0 {
            (width, height)
        } else {
            (height, width)
        }
    }

    /// Fit-centre placement of the turned image onto the target canvas.
    pub fn fit_rotated(
        src_w: i32,
        src_h: i32,
        target_w: i32,
        target_h: i32,
        turns: i32,
    ) -> Placement {
        let (w, h) = Self::rotated_size(src_w, src_h, turns);
        ImageShareFit::fit_center(w, h, target_w, target_h)
    }
}

/// Clockwise rotation first, then the mirror.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ExifCorrection {
    pub rotation_degrees: i32,
    pub flip_horizontal: bool,
    pub flip_vertical: bool,
}

impl ExifCorrection {
    pub fn is_identity(&self) -> bool {
        self.rotation_degrees == 0 && !self.flip_horizontal && !self.flip_vertical
    }
}

/// Port of mobile `ExifOrientation`.
pub struct ExifOrientation;

impl ExifOrientation {
    pub const NORMAL: i32 = 1;
    pub const FLIP_HORIZONTAL: i32 = 2;
    pub const ROTATE_180: i32 = 3;
    pub const FLIP_VERTICAL: i32 = 4;
    pub const TRANSPOSE: i32 = 5;
    pub const ROTATE_90: i32 = 6;
    pub const TRANSVERSE: i32 = 7;
    pub const ROTATE_270: i32 = 8;

    /// Unknown or absent tags decode as already upright.
    pub fn correction(orientation: i32) -> ExifCorrection {
        use ExifCorrection as C;
        match orientation {
            Self::FLIP_HORIZONTAL => C {
                rotation_degrees: 0,
                flip_horizontal: true,
                flip_vertical: false,
            },
            Self::ROTATE_180 => C {
                rotation_degrees: 180,
                flip_horizontal: false,
                flip_vertical: false,
            },
            Self::FLIP_VERTICAL => C {
                rotation_degrees: 0,
                flip_horizontal: false,
                flip_vertical: true,
            },
            Self::TRANSPOSE => C {
                rotation_degrees: 90,
                flip_horizontal: true,
                flip_vertical: false,
            },
            Self::ROTATE_90 => C {
                rotation_degrees: 90,
                flip_horizontal: false,
                flip_vertical: false,
            },
            Self::TRANSVERSE => C {
                rotation_degrees: -90,
                flip_horizontal: true,
                flip_vertical: false,
            },
            Self::ROTATE_270 => C {
                rotation_degrees: -90,
                flip_horizontal: false,
                flip_vertical: false,
            },
            _ => C::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{BoundingBox, RotatedBox};

    // ── mobile ImageShareInputTest ──────────────────────────────────────────

    #[test]
    fn exif_corrections_match_the_standard_orientation_tag() {
        use ExifOrientation as E;
        assert_eq!(
            E::correction(E::NORMAL),
            ExifCorrection { rotation_degrees: 0, flip_horizontal: false, flip_vertical: false }
        );
        assert_eq!(
            E::correction(E::FLIP_HORIZONTAL),
            ExifCorrection { rotation_degrees: 0, flip_horizontal: true, flip_vertical: false }
        );
        assert_eq!(
            E::correction(E::ROTATE_180),
            ExifCorrection { rotation_degrees: 180, flip_horizontal: false, flip_vertical: false }
        );
        assert_eq!(
            E::correction(E::FLIP_VERTICAL),
            ExifCorrection { rotation_degrees: 0, flip_horizontal: false, flip_vertical: true }
        );
        assert_eq!(
            E::correction(E::TRANSPOSE),
            ExifCorrection { rotation_degrees: 90, flip_horizontal: true, flip_vertical: false }
        );
        assert_eq!(
            E::correction(E::ROTATE_90),
            ExifCorrection { rotation_degrees: 90, flip_horizontal: false, flip_vertical: false }
        );
        assert_eq!(
            E::correction(E::TRANSVERSE),
            ExifCorrection { rotation_degrees: -90, flip_horizontal: true, flip_vertical: false }
        );
        assert_eq!(
            E::correction(E::ROTATE_270),
            ExifCorrection { rotation_degrees: -90, flip_horizontal: false, flip_vertical: false }
        );
    }

    #[test]
    fn exif_absent_or_unknown_tag_decodes_upright() {
        use ExifOrientation as E;
        assert!(E::correction(0).is_identity());
        assert!(E::correction(99).is_identity());
        assert!(E::correction(E::NORMAL).is_identity());
    }

    #[test]
    fn sample_size_halves_until_the_longest_side_fits() {
        assert_eq!(ImageShareFit::sample_size(4000, 3000, 1000), 4);
        assert_eq!(ImageShareFit::sample_size(8000, 1000, 2400), 2);
        assert_eq!(ImageShareFit::sample_size(1000, 500, 1000), 1);
        assert_eq!(ImageShareFit::sample_size(100, 100, 100), 1);
    }

    #[test]
    fn sample_size_degenerate_inputs_stays_one() {
        assert_eq!(ImageShareFit::sample_size(0, 100, 100), 1);
        assert_eq!(ImageShareFit::sample_size(100, 0, 100), 1);
        assert_eq!(ImageShareFit::sample_size(100, 100, 0), 1);
        assert_eq!(ImageShareFit::sample_size(-5, -5, -5), 1);
    }

    #[test]
    fn fit_center_letterboxes_and_centres() {
        let p = |l, t, w, h| Placement { left: l, top: t, width: w, height: h };
        assert_eq!(ImageShareFit::fit_center(100, 50, 400, 400), p(0, 100, 400, 200));
        assert_eq!(ImageShareFit::fit_center(50, 100, 400, 400), p(100, 0, 200, 400));
        assert_eq!(ImageShareFit::fit_center(100, 100, 200, 400), p(0, 100, 200, 200));
        assert_eq!(ImageShareFit::fit_center(200, 100, 100, 100), p(0, 25, 100, 50));
    }

    #[test]
    fn fit_center_degenerate_source_stays_target_sized() {
        let p = |l, t, w, h| Placement { left: l, top: t, width: w, height: h };
        assert_eq!(ImageShareFit::fit_center(0, 10, 40, 40), p(0, 0, 40, 40));
        assert_eq!(ImageShareFit::fit_center(10, 10, 0, 0), p(0, 0, 0, 0));
    }

    // ── mobile ImageShareRefitTest ──────────────────────────────────────────

    const PICTURE_W: i32 = 3024;
    const PICTURE_H: i32 = 4032;
    const PORTRAIT: (i32, i32) = (1080, 2400);
    const LANDSCAPE: (i32, i32) = (2400, 1080);

    fn placement(target: (i32, i32), turns: i32) -> Placement {
        ImageRotation::fit_rotated(PICTURE_W, PICTURE_H, target.0, target.1, turns)
    }

    fn pixel_of(p: &Placement, u: f32, v: f32) -> (i32, i32) {
        (
            round_to_i32(p.left as f32 + u * p.width as f32),
            round_to_i32(p.top as f32 + v * p.height as f32),
        )
    }

    fn assert_point_lands(before: &Placement, after: &Placement, what: &str) {
        let refit = ImageShareFit::refit(before, after);
        let landmarks = [
            (0.0f32, 0.0f32),
            (1.0, 0.0),
            (0.0, 1.0),
            (1.0, 1.0),
            (0.5, 0.5),
            (0.0, 0.5),
            (1.0, 0.5),
            (0.5, 0.0),
            (0.5, 1.0),
            (0.25, 0.75),
            (0.8, 0.1),
        ];
        for (u, v) in landmarks {
            let (ox, oy) = pixel_of(before, u, v);
            let (nx, ny) = pixel_of(after, u, v);
            assert!(
                (nx - refit.x(ox)).abs() <= 1,
                "{what}: u={u} v={v} — x moved to {}, should be {nx}",
                refit.x(ox)
            );
            assert!(
                (ny - refit.y(oy)).abs() <= 1,
                "{what}: u={u} v={v} — y moved to {}, should be {ny}",
                refit.y(oy)
            );
        }
    }

    #[test]
    fn turning_the_window_carries_every_point_of_the_picture_onto_itself() {
        for turns in 0..4 {
            assert_point_lands(
                &placement(PORTRAIT, turns),
                &placement(LANDSCAPE, turns),
                &format!("portrait -> landscape, turns={turns}"),
            );
            assert_point_lands(
                &placement(LANDSCAPE, turns),
                &placement(PORTRAIT, turns),
                &format!("landscape -> portrait, turns={turns}"),
            );
        }
    }

    #[test]
    fn it_is_a_uniform_scale_and_not_a_rotation() {
        for turns in 0..4 {
            let before = placement(PORTRAIT, turns);
            let after = placement(LANDSCAPE, turns);
            let refit = ImageShareFit::refit(&before, &after);
            assert!(
                (refit.scale_x - refit.scale_y).abs() < 0.01,
                "turns={turns}: scale {} vs {}",
                refit.scale_x,
                refit.scale_y
            );
            assert!(
                (after.left as f32 - before.left as f32 * refit.scale_x - refit.offset_x).abs()
                    <= 0.5
            );
            assert!(
                (after.top as f32 - before.top as f32 * refit.scale_y - refit.offset_y).abs()
                    <= 0.5
            );
            let box_left = before.left + 100;
            let box_top = before.top + 40;
            let box_right = box_left + 60;
            let box_bottom = box_top + 60;
            assert!(refit.x(box_left) < refit.x(box_right));
            assert!(refit.y(box_top) < refit.y(box_bottom));
            assert!(
                (refit.x(box_right) - refit.x(box_left) - (refit.y(box_bottom) - refit.y(box_top)))
                    .abs()
                    <= 1
            );
        }
    }

    #[test]
    fn a_detect_box_encloses_the_glyphs_in_both_composites() {
        let before = placement(PORTRAIT, 0);
        let after = placement(LANDSCAPE, 0);
        let refit = ImageShareFit::refit(&before, &after);
        let (left, top) = pixel_of(&before, 0.2, 0.4);
        let (right, _) = pixel_of(&before, 0.8, 0.4);
        let (_, bottom) = pixel_of(&before, 0.2, 0.5);
        let moved = BoundingBox::from_ltrb(
            refit.x(left),
            refit.y(top),
            refit.x(right),
            refit.y(bottom),
        );
        let (el, et) = pixel_of(&after, 0.2, 0.4);
        let (er, _) = pixel_of(&after, 0.8, 0.4);
        let (_, eb) = pixel_of(&after, 0.2, 0.5);
        assert!((moved.left() - el).abs() <= 1);
        assert!((moved.top() - et).abs() <= 1);
        assert!((moved.right() - er).abs() <= 1);
        assert!((moved.bottom() - eb).abs() <= 1);
        assert!(moved.width() > 0 && moved.height() > 0);
    }

    #[test]
    fn the_same_container_is_the_identity() {
        let p = placement(PORTRAIT, 0);
        let refit = ImageShareFit::refit(&p, &p);
        assert!(refit.is_identity());
        for value in [0, 1, 539, 1080, 2400] {
            assert_eq!(value, refit.x(value));
            assert_eq!(value, refit.y(value));
        }
    }

    #[test]
    fn a_degenerate_axis_is_left_alone_rather_than_given_a_bogus_transform() {
        let nothing_known = ImageShareFit::refit(
            &Placement { left: 0, top: 0, width: 0, height: 0 },
            &Placement { left: 10, top: 20, width: 100, height: 100 },
        );
        assert!(nothing_known.is_identity());
        for value in [0, 1, 50, 1080] {
            assert_eq!(value, nothing_known.x(value));
            assert_eq!(value, nothing_known.y(value));
        }
        let new_side_degenerate = ImageShareFit::refit(
            &Placement { left: 0, top: 100, width: 1080, height: 1440 },
            &Placement { left: 0, top: 0, width: 0, height: 0 },
        );
        assert!(new_side_degenerate.is_identity());
        assert_eq!(539, new_side_degenerate.x(539));
        assert_eq!(820, new_side_degenerate.y(820));
        let half_known = ImageShareFit::refit(
            &Placement { left: 0, top: 0, width: 100, height: 0 },
            &Placement { left: 0, top: 0, width: 200, height: 100 },
        );
        assert!(!half_known.is_identity());
        assert_eq!(2.0, half_known.scale_x);
        assert_eq!(0.0, half_known.offset_x);
        assert_eq!(1.0, half_known.scale_y);
        assert_eq!(0.0, half_known.offset_y);
        assert_eq!(300, half_known.x(150));
        assert_eq!(150, half_known.y(150));
    }

    // ── ImageRotation + quad helper parity ─────────────────────────────────

    #[test]
    fn image_rotation_swaps_extents_on_quarter_turns() {
        assert_eq!(ImageRotation::rotated_size(40, 10, 0), (40, 10));
        assert_eq!(ImageRotation::rotated_size(40, 10, 1), (10, 40));
        assert_eq!(ImageRotation::rotated_size(40, 10, 2), (40, 10));
        assert_eq!(ImageRotation::rotated_size(40, 10, 3), (10, 40));
        assert_eq!(ImageRotation::turn(0, true), 1);
        assert_eq!(ImageRotation::turn(0, false), 3);
        assert_eq!(ImageRotation::turn(3, true), 0);
        assert_eq!(ImageRotation::degrees(2), 180.0);
    }

    #[test]
    fn refit_moves_a_rotated_box_its_corners_and_keeps_its_orientation() {
        let refit = Refit { scale_x: 2.0, scale_y: 2.0, offset_x: 10.0, offset_y: 20.0 };
        let quad = RotatedBox::new(20.0, 30.0, 20.0, 10.0, 0.0, 1.0);
        let moved = crate::overlay::glyph::refit_rotated_box(&quad, &refit);
        assert!((moved.cx - 50.0).abs() < 0.01);
        assert!((moved.cy - 80.0).abs() < 0.01);
        assert!((moved.w - 40.0).abs() < 0.01);
        assert!((moved.h - 20.0).abs() < 0.01);
        assert!((moved.angle - 0.0).abs() < 0.01);
        let corners = moved.corners();
        assert!((corners[0].0 - 30.0).abs() < 0.01);
        assert!((corners[0].1 - 70.0).abs() < 0.01);
        assert!((corners[1].0 - 70.0).abs() < 0.01);
        assert!((corners[1].1 - 70.0).abs() < 0.01);
        assert!((corners[3].0 - 30.0).abs() < 0.01);
        assert!((corners[3].1 - 90.0).abs() < 0.01);
    }
}
