//! Single source of visual truth for both InstantJPDict hosts.
//!
//! The application surface uses Rune's own OKLCH design tokens
//! ([`rune::tok::theme`] + [`rune::tok::accent`]) exactly as mobile does, for
//! both light and dark appearances. The accessibility overlay is always dark
//! (`tok::theme(true)`) and uses the restored old-mobile exact glyph palette:
//! OCR `#FF7777`, screen/tree text `#FFA500`, highlight `#FFFF00`, and pure
//! `#FF0000` for the diff view.

pub use rune::tok::{accent, theme, type_, Theme};

use rune::{oklcha, oklch, Color, TextStyle};

/// Application theme tokens for the requested appearance.
pub fn app_theme(dark: bool) -> Theme {
    theme(dark)
}

/// Application accent colour for the requested appearance and accent slot.
pub fn app_accent(index: usize, dark: bool) -> Color {
    accent(index, dark)
}

/// The accessibility overlay is always dark, independent of app/system theme.
pub fn overlay_theme() -> Theme {
    theme(true)
}

// ---------------------------------------------------------------------------
// Exact overlay glyph palette (old mobile values)
// ---------------------------------------------------------------------------

/// OCR overlay glyphs: `#FF7777`.
pub fn ocr_color() -> Color {
    Color::srgb_u8(0xFF, 0x77, 0x77)
}

/// Screen/tree-text glyphs: `#FFA500`.
pub fn screen_text_color() -> Color {
    Color::srgb_u8(0xFF, 0xA5, 0x00)
}

/// Highlighted / selected glyphs: `#FFFF00`.
pub fn highlight_color() -> Color {
    Color::srgb_u8(0xFF, 0xFF, 0x00)
}

/// Pure red OCR transcription in the diff view: `#FF0000`.
pub fn diff_red() -> Color {
    Color::srgb_u8(0xFF, 0x00, 0x00)
}

/// Source tint for non-head alternatives candidates (old PC/mobile `#96CDFF`).
pub fn source_tint() -> Color {
    Color::srgb_u8(0x96, 0xCD, 0xFF)
}

/// Error text colour for form hints and status.
pub fn error_color() -> Color {
    oklch(0.66, 0.19, 25.0)
}

/// Screenshot opacity under the overlay scrim.
pub const IMAGE_OPACITY: f32 = 0.86;

/// Overlay screenshot scrim (`oklcha(0, 0, 0, 0.22)`).
pub fn overlay_scrim() -> Color {
    oklcha(0.0, 0.0, 0.0, 0.22)
}

/// App modal full-screen scrim (`oklcha(0, 0, 0, 0.62)`).
pub fn modal_scrim() -> Color {
    oklcha(0.0, 0.0, 0.0, 0.62)
}

/// Fallback overlay backdrop when no screenshot has arrived yet.
pub fn empty_backdrop() -> Color {
    oklch(0.08, 0.0, 0.0).alpha(0.82)
}

/// Optional annotation box fill (desktop debug/box overlay). Default off.
pub fn box_fill() -> Color {
    Color::srgb_u8(0, 0, 0).alpha(100.0 / 255.0)
}

/// How the lookup/alternatives panel is presented: mobile full-width sheet or
/// desktop side column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SheetStyle {
    BottomSheet,
    SideColumn { right: bool },
}

/// Neighbour list orientation (mobile horizontal strip vs desktop vertical
/// column).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Orientation {
    Horizontal,
    Vertical,
}

/// Input modality seam: touch vs pointer/desktop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputKind {
    Touch,
    Pointer,
}

/// Semantic tag colours for dictionary POS/JLPT chips, expressed once here so
/// the entry renderer never invents inline colours.
#[derive(Clone, Copy, Debug)]
pub struct TagColors {
    pub pos: Color,
    pub noun: Color,
    pub meta: Color,
    pub default: Color,
    pub text: Color,
}

/// Tag colours for the supplied theme (legible on the overlay dark sheet).
pub fn tag_colors(theme: &Theme) -> TagColors {
    let _ = theme;
    TagColors {
        pos: Color::srgb_u8(0x3B, 0x59, 0x7A),
        noun: Color::srgb_u8(0x3B, 0x7A, 0x59),
        meta: Color::srgb_u8(0x7A, 0x3B, 0x3B),
        default: Color::srgb_u8(0x45, 0x45, 0x45),
        text: Color::srgb_u8(0xFF, 0xFF, 0xFF),
    }
}

// ---------------------------------------------------------------------------
// Geometry / radii / spacing / panel metrics
// ---------------------------------------------------------------------------

/// Corner radii shared by both hosts (mobile design language).
pub mod radius {
    pub const CARD: f32 = 16.0;
    pub const SHEET: f32 = 16.0;
    pub const BUTTON: f32 = 12.0;
    pub const FIELD: f32 = 10.0;
    pub const CHIP: f32 = 6.0;
    pub const CHIP_ALT: f32 = 8.0;
    pub const MODAL: f32 = 20.0;
    pub const TOAST: f32 = 12.0;
    pub const FAB: f32 = 25.0;
    pub const TAG: f32 = 5.0;
    pub const PREVIEW: f32 = 12.0;
}

/// Common spacing steps.
pub mod space {
    pub const XS: f32 = 4.0;
    pub const SM: f32 = 8.0;
    pub const MD: f32 = 12.0;
    pub const LG: f32 = 14.0;
    pub const XL: f32 = 16.0;
}

/// Panel / sheet metrics from the mobile overlay.
pub mod sheet {
    /// Bottom/top sheet height as a fraction of the image height.
    pub const HEIGHT_RATIO: f32 = 0.42;
    pub const MIN_HEIGHT: f32 = 180.0;
    pub const MAX_HEIGHT: f32 = 440.0;
    pub const PADDING: f32 = 12.0;
    pub const GAP: f32 = 8.0;
    /// Enter/exit transition slide distance.
    pub const TRANSITION_OFFSET: f32 = 28.0;
    /// Gap between the sheet and the neighbour strip / status chip.
    pub const CHIP_GAP: f32 = 6.0;
    /// Gap reserved near the tapped char when deciding top vs bottom sheet.
    pub const SIDE_GUARD: f32 = 58.0;
    pub const HEADER_BUTTON: f32 = 32.0;
    pub const HEADER_BUTTON_RADIUS: f32 = 16.0;
    pub const DESCRIPTION_WIDTH: f32 = 278.0;
    /// Desktop side-column logical width.
    pub const SIDE_COLUMN_WIDTH: f32 = 300.0;
    /// Desktop neighbour-column logical width.
    pub const NEIGHBOR_COLUMN_WIDTH: f32 = 42.0;
}

/// Glyph layer metrics (old mobile fit ratios).
pub mod glyph {
    pub const PAD_RATIO: f32 = 0.15;
    pub const PAD_MIN: f32 = 2.0;
    pub const PAD_MAX: f32 = 8.0;
    /// Base font size fraction of the glyph box height.
    pub const FONT_SCALE: f32 = 0.90;
    /// Halfwidth glyph shrink factor.
    pub const HALF_WIDTH_SCALE: f32 = 0.90;
    pub const MIN_FONT_SIZE: f32 = 6.0;
    /// PC ink-fit constants (kept for the optional desktop refine path).
    pub const DEFAULT_INK_RATIO: f32 = 0.85;
    pub const GLYPH_FILL_RATIO: f32 = 0.98;
    pub const GLYPH_FIT_RATIO: f32 = 0.92;
    pub const ASCII_GLYPH_SCALE: f32 = 0.90;
    /// Touch pan threshold in points.
    pub const PAN_THRESHOLD: f32 = 8.0;
    /// Pinch scale bounds.
    pub const MIN_SCALE: f32 = 0.5;
    pub const MAX_SCALE: f32 = 5.0;
}

/// Neighbour strip / alternatives metrics.
pub mod chips {
    pub const NEIGHBOR_SIZE: f32 = 34.0;
    pub const NEIGHBOR_GAP: f32 = 4.0;
    pub const NEIGHBOR_RADIUS: f32 = 6.0;
    pub const NEIGHBOR_SEPARATOR_HEIGHT: f32 = 24.0;
    pub const CANDIDATE_SIZE: f32 = 46.0;
    pub const CANDIDATE_GAP: f32 = 6.0;
    pub const CANDIDATE_RADIUS: f32 = 8.0;
    pub const PREVIEW_WIDTH: f32 = 96.0;
    pub const STRIP_HEIGHT: f32 = 46.0;
    pub const STRIP_RADIUS: f32 = 8.0;
    pub const STRIP_INSET: f32 = 8.0;
}

/// Shared control metrics from the app UI.
pub mod control {
    pub const BUTTON_MIN_HEIGHT: f32 = 46.0;
    pub const ROW_MIN_HEIGHT: f32 = 52.0;
    pub const SWITCH_WIDTH: f32 = 38.0;
    pub const SWITCH_HEIGHT: f32 = 22.0;
    pub const SWITCH_KNOB: f32 = 18.0;
    pub const RADIO_SIZE: f32 = 20.0;
    pub const PROGRESS_HEIGHT: f32 = 6.0;
    pub const FIELD_HEIGHT: f32 = 46.0;
    pub const FAB_HEIGHT: f32 = 50.0;
    pub const MODAL_WIDTH: f32 = 360.0;
    pub const MODAL_HEIGHT: f32 = 640.0;
}

// ---------------------------------------------------------------------------
// Typography scales
// ---------------------------------------------------------------------------

/// Named typography tokens: Rune's core scales plus the mobile component styles
/// and the dictionary card sizes.
pub mod typography {
    use rune::{tok::type_, TextStyle};

    /// 13 / 400 body copy.
    pub const BODY: TextStyle = type_::BODY;
    /// 11.5 / 600 section / caption / tags.
    pub const SECTION: TextStyle = type_::SECTION;
    /// 12 / 500 labels.
    pub const LABEL: TextStyle = type_::LABEL;
    /// 13 / 600 form labels.
    pub const FORM_LABEL: TextStyle = TextStyle::new(13.0, 600.0);

    pub const APP_TITLE: TextStyle = TextStyle::new(25.0, 700.0);
    pub const HEADLINE: TextStyle = TextStyle::new(26.0, 700.0);
    pub const TITLE: TextStyle = TextStyle::new(21.0, 650.0);
    pub const CARD_TITLE: TextStyle = TextStyle::new(16.0, 650.0);
    pub const SHEET_TITLE: TextStyle = TextStyle::new(18.0, 600.0);
    pub const MODAL_TITLE: TextStyle = TextStyle::new(19.0, 650.0);
    pub const BUTTON: TextStyle = TextStyle::new(14.0, 600.0);
    pub const BUTTON_STRONG: TextStyle = TextStyle::new(14.0, 650.0);

    // Dictionary card typography.
    pub const ENTRY_TERM: TextStyle = TextStyle::new(20.0, 600.0);
    pub const ENTRY_BODY: TextStyle = TextStyle::new(15.0, 400.0);
    pub const ENTRY_RUBY: TextStyle = TextStyle::new(9.0, 400.0);
    pub const ENTRY_EXAMPLE_JP: TextStyle = TextStyle::new(16.0, 400.0);
    pub const ENTRY_EXAMPLE_EN: TextStyle = TextStyle::new(14.0, 400.0);
    pub const ENTRY_CITATION: TextStyle = TextStyle::new(11.0, 400.0);
    pub const ENTRY_TAG: TextStyle = TextStyle::new(10.0, 700.0);
    pub const ENTRY_META: TextStyle = TextStyle::new(12.0, 400.0);
    pub const ENTRY_KANJI: TextStyle = TextStyle::new(48.0, 700.0);

    /// Component font mapping used by the generic app-UI node tree.
    pub fn component_font(style: &str) -> TextStyle {
        match style {
            "title" => TITLE,
            "headline" => HEADLINE,
            "caption" | "meta" => SECTION,
            "label" => FORM_LABEL,
            _ => BODY,
        }
    }
}

/// Style helpers commonly needed by components.
pub fn body_font() -> TextStyle {
    typography::BODY
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_theme_is_the_rune_token_table() {
        for dark in [false, true] {
            let ours = app_theme(dark);
            let theirs = theme(dark);
            assert_eq!(format!("{:?}", ours), format!("{:?}", theirs));
            assert_eq!(app_accent(0, dark), accent(0, dark));
        }
    }

    #[test]
    fn overlay_is_always_the_dark_theme() {
        assert_eq!(
            format!("{:?}", overlay_theme()),
            format!("{:?}", theme(true))
        );
    }

    #[test]
    fn overlay_palette_constants_are_exact() {
        assert_eq!(ocr_color(), Color::srgb_u8(0xFF, 0x77, 0x77));
        assert_eq!(screen_text_color(), Color::srgb_u8(0xFF, 0xA5, 0x00));
        assert_eq!(highlight_color(), Color::srgb_u8(0xFF, 0xFF, 0x00));
        assert_eq!(diff_red(), Color::srgb_u8(0xFF, 0x00, 0x00));
        assert_eq!(IMAGE_OPACITY, 0.86);
    }

    #[test]
    fn component_fonts_follow_mobile_scale() {
        assert_eq!(typography::component_font("title").size, 21.0);
        assert_eq!(typography::component_font("headline").weight, 700.0);
        assert_eq!(typography::component_font("caption"), type_::SECTION);
        assert_eq!(typography::component_font("label").size, 13.0);
        assert_eq!(typography::component_font("unknown"), type_::BODY);
    }
}
