//! Manual lookup query preparation shared by both apps (#89 / #108).
//!
//! Port of mobile `ManualLookupQuery.kt` plus the manual input scope rule
//! (`OcrOverlayStateController.inputScope`). A tap searches a 20-character
//! window starting at the tapped character; the manual box searches the same
//! window starting at its first non-whitespace character. Japanese text passes
//! through untouched; ASCII is converted from romaji before the ordinary
//! dictionary chain runs.

use crate::util::romaji;

/// The tap path's window length: `lookup_term` searches at most 20 chars.
pub const LOOKUP_WINDOW: usize = 20;

/// Trim leading whitespace and cap at [`LOOKUP_WINDOW`] characters.
pub fn input_scope(text: &str) -> String {
    text.trim_start().chars().take(LOOKUP_WINDOW).collect()
}

/// True when the text already contains something Japanese.
pub fn has_japanese(text: &str) -> bool {
    text.chars().any(|c| {
        ('\u{3041}'..='\u{3096}').contains(&c)          // hiragana
            || ('\u{30A1}'..='\u{30FA}').contains(&c)   // katakana
            || ('\u{4E00}'..='\u{9FFF}').contains(&c)   // CJK unified ideographs
            || ('\u{3400}'..='\u{4DBF}').contains(&c)   // CJK extension A
            || ('\u{FF66}'..='\u{FF9D}').contains(&c)   // half-width katakana
            || c == '\u{30FC}'                          // prolonged sound mark
    })
}

/// The first query to try. Japanese passes through; ASCII is converted from
/// romaji. A blank box yields `None`.
pub fn primary_query(text: &str) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if has_japanese(trimmed) {
        Some(trimmed.to_string())
    } else {
        Some(romaji::to_kana(trimmed))
    }
}

/// Katakana spellings to try when the primary query found nothing. Only
/// hiragana-bearing, kanji-free queries get this: a kanji query has no
/// meaningful katakana form, and a query that is already katakana is its own
/// fallback.
pub fn katakana_fallbacks(primary: &str) -> Vec<String> {
    let has_hiragana = primary
        .chars()
        .any(|c| ('\u{3041}'..='\u{3096}').contains(&c));
    if !has_hiragana {
        return Vec::new();
    }
    let has_kanji = primary.chars().any(|c| {
        ('\u{4E00}'..='\u{9FFF}').contains(&c) || ('\u{3400}'..='\u{4DBF}').contains(&c)
    });
    if has_kanji {
        return Vec::new();
    }
    romaji::katakana_variants(primary)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Ported from mobile ManualLookupQueryTest.kt.
    #[test]
    fn ascii_goes_through_romaji_and_japanese_passes_through() {
        assert_eq!(primary_query("neko").as_deref(), Some("ねこ"));
        assert_eq!(primary_query("ねこ").as_deref(), Some("ねこ"));
        assert_eq!(primary_query("猫").as_deref(), Some("猫"));
        assert_eq!(primary_query("   "), None);
    }

    #[test]
    fn japanese_script_is_detected_across_the_scripts_the_app_can_receive() {
        assert!(has_japanese("ねこ"));
        assert!(has_japanese("テスト"));
        assert!(has_japanese("猫"));
        assert!(has_japanese("ｶﾀｶﾅ"));
        assert!(!has_japanese("neko"));
    }

    #[test]
    fn katakana_fallback_is_offered_only_for_hiragana_queries() {
        assert!(katakana_fallbacks("てすと").contains(&"テスト".to_string()));
        assert!(katakana_fallbacks("びいる").contains(&"ビール".to_string()));
        assert!(katakana_fallbacks("猫").is_empty());
        assert!(katakana_fallbacks("テスト").is_empty());
    }

    #[test]
    fn input_scope_trims_and_caps_at_twenty_characters() {
        assert_eq!(input_scope("食べる"), "食べる");
        assert_eq!(input_scope("  食べる"), "食べる");
        assert_eq!(input_scope("   "), "");
        assert_eq!(input_scope(&"あ".repeat(21)), "あ".repeat(20));
        assert_eq!(input_scope("").chars().count(), 0);
    }
}
