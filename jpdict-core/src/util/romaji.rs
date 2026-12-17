//! Hepburn-style romaji to kana for the manual lookup's Japanese mode (#108).
//!
//! Port of mobile `Romaji.kt`: a front door to the ordinary kana lookup, not a
//! second search path. Japanese characters pass through untouched. Covered:
//! Hepburn and common alternative spellings (`si`/`shi`, `tu`/`tsu`,
//! `zi`/`ji`, `hu`/`fu`, `di`/`du`), small-kana `x`/`l` forms, doubled
//! consonants and `n`/`m` before a consonant. Macrons (`tōkyō`) normalize to
//! their vowel sequences first.

use std::sync::OnceLock;

static TABLE: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();
static CONSONANTS: &str = "bcdfghjklmnpqrstvwxyz";
static KATAKANA_VOWELS: &[char] = &['ア', 'イ', 'ウ', 'エ', 'オ'];

fn table() -> &'static [(&'static str, &'static str)] {
    TABLE.get_or_init(|| {
        let mut rows: Vec<(&'static str, &'static str)> = vec![
            // Vowels and the common small-kana spellings.
            ("a", "あ"), ("i", "い"), ("u", "う"), ("e", "え"), ("o", "お"),
            ("xa", "ぁ"), ("xi", "ぃ"), ("xu", "ぅ"), ("xe", "ぇ"), ("xo", "ぉ"),
            ("la", "ぁ"), ("li", "ぃ"), ("lu", "ぅ"), ("le", "ぇ"), ("lo", "ぉ"),
            ("xya", "ゃ"), ("xyu", "ゅ"), ("xyo", "ょ"),
            ("lya", "ゃ"), ("lyu", "ゅ"), ("lyo", "ょ"),
            ("xtu", "っ"), ("xtsu", "っ"), ("ltu", "っ"), ("ltsu", "っ"),
            ("xwa", "ゎ"), ("lwa", "ゎ"),
            // K
            ("ka", "か"), ("ki", "き"), ("ku", "く"), ("ke", "け"), ("ko", "こ"),
            ("kya", "きゃ"), ("kyu", "きゅ"), ("kyo", "きょ"),
            ("kwa", "くぁ"), ("kwi", "くぃ"), ("kwu", "くぅ"), ("kwe", "くぇ"), ("kwo", "くぉ"),
            // S
            ("sa", "さ"), ("shi", "し"), ("si", "し"), ("su", "す"), ("se", "せ"), ("so", "そ"),
            ("sha", "しゃ"), ("shu", "しゅ"), ("sho", "しょ"),
            ("sya", "しゃ"), ("syu", "しゅ"), ("syo", "しょ"),
            ("she", "しぇ"),
            // T
            ("ta", "た"), ("chi", "ち"), ("ti", "ち"), ("tsu", "つ"), ("tu", "つ"),
            ("te", "て"), ("to", "と"),
            ("cha", "ちゃ"), ("chu", "ちゅ"), ("cho", "ちょ"),
            ("tya", "ちゃ"), ("tyu", "ちゅ"), ("tyo", "ちょ"),
            ("che", "ちぇ"),
            ("thi", "てぃ"), ("dhi", "でぃ"),
            // N
            ("na", "な"), ("ni", "に"), ("nu", "ぬ"), ("ne", "ね"), ("no", "の"),
            ("nya", "にゃ"), ("nyu", "にゅ"), ("nyo", "にょ"),
            // H
            ("ha", "は"), ("hi", "ひ"), ("fu", "ふ"), ("hu", "ふ"), ("he", "へ"), ("ho", "ほ"),
            ("hya", "ひゃ"), ("hyu", "ひゅ"), ("hyo", "ひょ"),
            ("fa", "ふぁ"), ("fi", "ふぃ"), ("fe", "ふぇ"), ("fo", "ふぉ"), ("fyu", "ふゅ"),
            // M
            ("ma", "ま"), ("mi", "み"), ("mu", "む"), ("me", "め"), ("mo", "も"),
            ("mya", "みゃ"), ("myu", "みゅ"), ("myo", "みょ"),
            // Y
            ("ya", "や"), ("yu", "ゆ"), ("yo", "よ"),
            // R
            ("ra", "ら"), ("ri", "り"), ("ru", "る"), ("re", "れ"), ("ro", "ろ"),
            ("rya", "りゃ"), ("ryu", "りゅ"), ("ryo", "りょ"),
            // W
            ("wa", "わ"), ("wo", "を"), ("wi", "うぃ"), ("we", "うぇ"),
            // G
            ("ga", "が"), ("gi", "ぎ"), ("gu", "ぐ"), ("ge", "げ"), ("go", "ご"),
            ("gya", "ぎゃ"), ("gyu", "ぎゅ"), ("gyo", "ぎょ"),
            // Z / J
            ("za", "ざ"), ("ji", "じ"), ("zi", "じ"), ("zu", "ず"), ("ze", "ぜ"), ("zo", "ぞ"),
            ("ja", "じゃ"), ("ju", "じゅ"), ("jo", "じょ"),
            ("jya", "じゃ"), ("jyu", "じゅ"), ("jyo", "じょ"),
            ("zya", "じゃ"), ("zyu", "じゅ"), ("zyo", "じょ"),
            // D
            ("da", "だ"), ("di", "ぢ"), ("du", "づ"), ("de", "で"), ("do", "ど"),
            ("dya", "ぢゃ"), ("dyu", "ぢゅ"), ("dyo", "ぢょ"),
            // B
            ("ba", "ば"), ("bi", "び"), ("bu", "ぶ"), ("be", "べ"), ("bo", "ぼ"),
            ("bya", "びゃ"), ("byu", "びゅ"), ("byo", "びょ"),
            // P
            ("pa", "ぱ"), ("pi", "ぴ"), ("pu", "ぷ"), ("pe", "ぺ"), ("po", "ぽ"),
            ("pya", "ぴゃ"), ("pyu", "ぴゅ"), ("pyo", "ぴょ"),
            // V
            ("va", "ゔぁ"), ("vi", "ゔぃ"), ("vu", "ゔ"), ("ve", "ゔぇ"), ("vo", "ゔぉ"),
        ];
        // Longest match first, stable for equal lengths (mirrors Kotlin's
        // `sortedByDescending { it.first.length }`).
        rows.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        rows
    })
}

/// Convert `input` to kana, preserving anything that is not romaji.
pub fn to_kana(input: &str) -> String {
    let text = normalize_macrons(&input.to_lowercase());
    if text.is_empty() {
        return text;
    }
    let table = table();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < text.len() {
        let c = text[i..].chars().next().expect("char boundary");
        let c_len = c.len_utf8();
        let next = text[i + c_len..].chars().next();

        // ん: n before a consonant, at the end, or before an apostrophe.
        // n before a vowel or y is a syllable (na/ni/nya), so the table
        // gets those first.
        if c == 'n'
            && (next.is_none()
                || next == Some('\'')
                || !matches!(
                    next,
                    Some('a' | 'i' | 'u' | 'e' | 'o' | 'A' | 'I' | 'U' | 'E' | 'O')
                ))
        {
            out.push('ん');
            i += if next == Some('\'') {
                c_len + '\''.len_utf8()
            } else {
                c_len
            };
            continue;
        }

        // ん: the common "shimbun" / "kanpai" spelling of m before b/p/m.
        if c == 'm' && matches!(next, Some('b' | 'p' | 'm')) {
            out.push('ん');
            i += c_len;
            continue;
        }

        // っ: a doubled consonant (gakkou, kitte, matcha's tch).
        if CONSONANTS.contains(c)
            && c != 'n'
            && (next == Some(c) || (c == 't' && next == Some('c')))
        {
            out.push('っ');
            i += c_len;
            continue;
        }

        // Skip separators that only exist to disambiguate syllables.
        if c == '\'' || c == '-' {
            i += c_len;
            continue;
        }

        if let Some((pattern, replacement)) = table.iter().find(|(pattern, _)| text[i..].starts_with(*pattern)) {
            out.push_str(replacement);
            i += pattern.len();
        } else {
            out.push(c);
            i += c_len;
        }
    }
    out
}

/// Hiragana to katakana for the same pronunciation. Non-kana passes through.
pub fn to_katakana(kana: &str) -> String {
    kana.chars()
        .map(|c| {
            if ('\u{3041}'..='\u{3096}').contains(&c) {
                char::from_u32(c as u32 + 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

/// Katakana spellings of a hiragana query, in the order worth trying: the
/// literal conversion first, then the loanword long-vowel spelling
/// (`びいる` -> `ビール`). Duplicates are dropped.
pub fn katakana_variants(hiragana: &str) -> Vec<String> {
    let direct = to_katakana(hiragana);
    let direct_chars: Vec<char> = direct.chars().collect();
    let mut long_vowels = String::with_capacity(direct.len());
    for (index, c) in direct_chars.iter().enumerate() {
        let previous = if index > 0 {
            Some(direct_chars[index - 1])
        } else {
            None
        };
        let vowel_after_consonant = KATAKANA_VOWELS.contains(c)
            && previous.is_some_and(|p| {
                ('\u{30A1}'..='\u{30FA}').contains(&p) && !KATAKANA_VOWELS.contains(&p) && p != 'ン'
            });
        if vowel_after_consonant {
            long_vowels.push('ー');
        } else {
            long_vowels.push(*c);
        }
    }
    if direct == long_vowels {
        vec![direct]
    } else {
        vec![direct, long_vowels]
    }
}

fn normalize_macrons(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            'ā' => out.push_str("aa"),
            'ī' => out.push_str("ii"),
            'ū' => out.push_str("uu"),
            'ē' => out.push_str("ee"),
            'ō' => out.push_str("ou"),
            _ => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // Ported from mobile RomajiTest.kt.
    #[test]
    fn hepburn_words_become_the_kana_the_dictionary_uses() {
        assert_eq!(to_kana("neko"), "ねこ");
        assert_eq!(to_kana("taberu"), "たべる");
        assert_eq!(to_kana("shinjuku"), "しんじゅく");
        assert_eq!(to_kana("tori"), "とり");
        assert_eq!(to_kana("toukyou"), "とうきょう");
        assert_eq!(to_kana("oosaka"), "おおさか");
        assert_eq!(to_kana("tōkyō"), "とうきょう");
    }

    #[test]
    fn common_alternative_spellings_reach_the_same_kana() {
        assert_eq!(to_kana("si"), "し");
        assert_eq!(to_kana("shi"), "し");
        assert_eq!(to_kana("tu"), "つ");
        assert_eq!(to_kana("tsu"), "つ");
        assert_eq!(to_kana("zi"), "じ");
        assert_eq!(to_kana("ji"), "じ");
        assert_eq!(to_kana("hu"), "ふ");
        assert_eq!(to_kana("fu"), "ふ");
        assert_eq!(to_kana("ti"), "ち");
        assert_eq!(to_kana("chi"), "ち");
    }

    #[test]
    fn small_tsu_and_sokuon_are_handled() {
        assert_eq!(to_kana("gakkou"), "がっこう");
        assert_eq!(to_kana("matcha"), "まっちゃ");
        assert_eq!(to_kana("kitte"), "きって");
        assert_eq!(to_kana("zasshi"), "ざっし");
    }

    #[test]
    fn nasal_before_a_consonant_is_hatsuon_not_a_syllable() {
        assert_eq!(to_kana("shimbun"), "しんぶん");
        assert_eq!(to_kana("kanpai"), "かんぱい");
        assert_eq!(to_kana("genki"), "げんき");
        assert_eq!(to_kana("onna"), "おんな");
        assert_eq!(to_kana("n"), "ん");
        assert_eq!(to_kana("kin'youbi"), "きんようび");
    }

    #[test]
    fn already_japanese_text_passes_through() {
        assert_eq!(to_kana("ねこ"), "ねこ");
        assert_eq!(to_kana("猫"), "猫");
        assert_eq!(to_kana(""), "");
    }

    #[test]
    fn uppercase_input_is_folded_and_small_kana_forms_work() {
        assert_eq!(to_kana("NEKO"), "ねこ");
        assert_eq!(to_kana("xtu"), "っ");
        assert_eq!(to_kana("xya"), "ゃ");
        assert_eq!(to_kana("la"), "ぁ");
    }

    #[test]
    fn katakana_variants_cover_loanword_spelling() {
        assert_eq!(to_katakana("てすと"), "テスト");
        assert_eq!(
            katakana_variants("びいる"),
            vec!["ビイル".to_string(), "ビール".to_string()]
        );
        assert_eq!(
            katakana_variants("こおひい"),
            vec!["コオヒイ".to_string(), "コーヒー".to_string()]
        );
        assert_eq!(
            katakana_variants("テスト")
                .into_iter()
                .filter(|v| v != "テスト")
                .collect::<Vec<_>>(),
            Vec::<String>::new()
        );
    }
}
