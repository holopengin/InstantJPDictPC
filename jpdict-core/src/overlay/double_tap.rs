//! Pure double-tap zoom toggle math (`#59` / `#72`).
//!
//! Port of mobile `DoubleTapZoom.kt` with no Android types. The preference
//! (`double_tap_zoom`) lives in [`crate::app_settings::AppSettings`]; the view
//! owns double-tap timing and applies the returned camera state.

use serde::{Deserialize, Serialize};

/// Zoomed level toggled to from rest.
pub const ZOOMED_SCALE: f32 = 2.5;
/// Pinch floor (below the fit-to-view: long lines can shrink to fit the strip).
pub const MIN_SCALE: f32 = 0.5;
/// The un-zoomed rest level (the fit-to-view, distinct from [`MIN_SCALE`]).
pub const REST_SCALE: f32 = 1.0;
pub const MAX_SCALE: f32 = 5.0;
pub const ANIM_DURATION_MS: u64 = 200;
/// Scales at or below this count as "at rest" -> double-tap zooms in.
pub const REST_THRESHOLD: f32 = 1.05;

/// Plain camera state after a double-tap (`screen = local * scale + trans`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ZoomState {
    pub scale: f32,
    pub trans_x: f32,
    pub trans_y: f32,
}

impl Default for ZoomState {
    fn default() -> Self {
        Self {
            scale: REST_SCALE,
            trans_x: 0.0,
            trans_y: 0.0,
        }
    }
}

/// Port of mobile `DoubleTapZoom.toggle`, using the default [`ZOOMED_SCALE`].
pub fn toggle(
    current_scale: f32,
    current_trans_x: f32,
    current_trans_y: f32,
    focus_x: f32,
    focus_y: f32,
) -> ZoomState {
    toggle_to(
        current_scale,
        current_trans_x,
        current_trans_y,
        focus_x,
        focus_y,
        ZOOMED_SCALE,
    )
}

/// [`toggle`] with an explicit zoomed target (clamped to the pinch range).
pub fn toggle_to(
    current_scale: f32,
    current_trans_x: f32,
    current_trans_y: f32,
    focus_x: f32,
    focus_y: f32,
    zoomed_scale: f32,
) -> ZoomState {
    if current_scale > REST_THRESHOLD {
        return ZoomState {
            scale: REST_SCALE,
            trans_x: 0.0,
            trans_y: 0.0,
        };
    }
    let target = zoomed_scale.clamp(MIN_SCALE, MAX_SCALE);
    let safe_scale = current_scale.max(0.01);
    let factor = target / safe_scale;
    ZoomState {
        scale: target,
        trans_x: focus_x - (focus_x - current_trans_x) * factor,
        trans_y: focus_y - (focus_y - current_trans_y) * factor,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Ported from mobile DoubleTapZoomTest.kt.
    #[test]
    fn toggle_from_rest_zooms_to_default_level() {
        let next = toggle(1.0, 0.0, 0.0, 100.0, 200.0);
        assert_eq!(next.scale, 2.5);
    }

    #[test]
    fn toggle_from_zoomed_resets_to_identity() {
        let next = toggle(2.5, -300.0, -400.0, 100.0, 200.0);
        assert_eq!(next.scale, 1.0);
        assert_eq!(next.trans_x, 0.0);
        assert_eq!(next.trans_y, 0.0);
    }

    #[test]
    fn zoom_in_keeps_tap_point_stationary() {
        let next = toggle(1.0, 0.0, 0.0, 100.0, 200.0);
        assert!((100.0 - (100.0 * next.scale + next.trans_x)).abs() < 1e-3);
        assert!((200.0 - (200.0 * next.scale + next.trans_y)).abs() < 1e-3);
    }

    #[test]
    fn zoom_in_from_panned_state_keeps_focus_stationary() {
        let next = toggle(1.0, 50.0, -30.0, 400.0, 500.0);
        assert_eq!(next.scale, 2.5);
        let local_x = 400.0 - 50.0;
        let local_y = 500.0 + 30.0;
        assert!((400.0 - (local_x * next.scale + next.trans_x)).abs() < 1e-3);
        assert!((500.0 - (local_y * next.scale + next.trans_y)).abs() < 1e-3);
    }

    #[test]
    fn zoom_target_clamps_to_max_scale() {
        let next = toggle_to(1.0, 0.0, 0.0, 100.0, 200.0, 9.0);
        assert_eq!(next.scale, 5.0);
    }

    #[test]
    fn pinch_zoomed_state_double_tap_resets() {
        let next = toggle(1.8, 10.0, 20.0, 100.0, 200.0);
        assert_eq!(next.scale, 1.0);
        assert_eq!(next.trans_x, 0.0);
        assert_eq!(next.trans_y, 0.0);
    }

    #[test]
    fn slight_drift_above_one_still_counts_as_rest() {
        let next = toggle(1.02, 0.0, 0.0, 100.0, 200.0);
        assert_eq!(next.scale, 2.5);
    }

    #[test]
    fn the_floor_and_the_rest_level_are_distinct() {
        assert!(MIN_SCALE < REST_SCALE);
        assert_eq!(REST_SCALE, 1.0);
        let from_zoomed = toggle(ZOOMED_SCALE, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(from_zoomed.scale, REST_SCALE);
    }
}
