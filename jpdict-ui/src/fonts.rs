//! Canonical bundled fonts and `AppSpec` registration helpers.
//!
//! The bytes are included directly from the PC repository's canonical `fonts/`
//! directory. Both hosts register the same bytes through Rune's `AppSpec` and
//! select the family slot from the shared [`FontFace`].

use jpdict_core::overlay_font::{FontFace, SANS_ASSET, SERIF_ASSET};

/// Canonical Noto Sans JP Regular bytes.
pub const SANS_FONT: &[u8] = include_bytes!("../../fonts/NotoSansJP-Regular.ttf");
/// Canonical Noto Serif JP Regular bytes.
pub const SERIF_FONT: &[u8] = include_bytes!("../../fonts/NotoSerifJP-Regular.ttf");

/// Both bundled faces in `AppSpec::fonts` order.
pub const FONTS: [&[u8]; 2] = [SANS_FONT, SERIF_FONT];

/// Family names as registered in the font database / `name` table.
pub const SANS_FAMILY: &str = "Noto Sans JP";
pub const SERIF_FAMILY: &str = "Noto Serif JP";

/// Bundled font bytes for a face.
pub fn font_bytes(face: FontFace) -> &'static [u8] {
    match face {
        FontFace::Sans => SANS_FONT,
        FontFace::Serif => SERIF_FONT,
    }
}

/// Font family name for a face.
pub fn family_name(face: FontFace) -> &'static str {
    match face {
        FontFace::Sans => SANS_FAMILY,
        FontFace::Serif => SERIF_FAMILY,
    }
}

/// `AppSpec::families` pair matching `AppSpec::fonts = FONTS`: both the sans
/// and mono slots use the selected face's family so any fallback stays in the
/// chosen face rather than switching to a system font.
pub fn families_for(face: FontFace) -> (&'static str, &'static str) {
    let family = family_name(face);
    (family, family)
}

/// Asset file name for a face (same canonical names on Android/PC).
pub fn asset_name(face: FontFace) -> &'static str {
    match face {
        FontFace::Sans => SANS_ASSET,
        FontFace::Serif => SERIF_ASSET,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn font_bytes_are_ttf() {
        for bytes in FONTS {
            assert!(bytes.len() > 100_000, "font unexpectedly small");
            // TrueType / OpenType sfnt magic (0x00010000, "OTTO", "ttcf").
            assert!(
                bytes.starts_with(&[0, 1, 0, 0])
                    || bytes.starts_with(b"OTTO")
                    || bytes.starts_with(b"ttcf"),
                "not a font file"
            );
        }
    }

    #[test]
    fn face_mapping_matches_core_metadata() {
        for face in [FontFace::Sans, FontFace::Serif] {
            assert_eq!(family_name(face), face.family_name());
            assert_eq!(asset_name(face), face.asset_name());
            assert_eq!(families_for(face), (family_name(face), family_name(face)));
        }
        assert_eq!(font_bytes(FontFace::Sans), SANS_FONT);
        assert_eq!(font_bytes(FontFace::Serif), SERIF_FONT);
    }
}
