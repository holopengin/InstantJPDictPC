//! Pure overlay helpers shared by the desktop and Android hosts.
//!
//! Everything here is owned plain data with no UI/DB/network dependency:
//! image-share placement + refit + rotation/EXIF math, double-tap zoom,
//! copy-target rules, controller action policy, and glyph sizing/hit helpers.

pub mod copy_targets;
pub mod double_tap;
pub mod gamepad;
pub mod glyph;
pub mod image_refit;

pub use copy_targets::*;
pub use double_tap::*;
pub use gamepad::{
    alternatives_delta, is_handled_key_name, navigate_direction, repeat_interval_ms,
    resolve_gamepad_action, resolve_gamepad_action_name, GamepadKey,
};
pub use glyph::{
    chip_text, glyph_box_fit_scale, glyph_draw_scale, glyph_fit_scale, glyph_font_size,
    glyph_hit_rect_image, glyph_rect_points, line_glyph_px, line_text_px, nearest_glyph,
    paint_size_for, refit_rotated_box, vertical_glyph, vertical_text, ASCII_GLYPH_SCALE,
    BOX_FIT_SCALE_FLOOR, DEFAULT_INK_RATIO, GLYPH_FILL_RATIO, GLYPH_FIT_RATIO,
    GLYPH_PAINT_RATIO,
};
pub use image_refit::*;
