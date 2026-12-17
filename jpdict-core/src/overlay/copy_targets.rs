//! Lookup copy-target rules (`#66`), ported from mobile `LookupCopyTargets.kt`.
//!
//! Pure so both platforms (and the shared UI) copy exactly the same strings
//! and confirmations.

use serde::{Deserialize, Serialize};

use crate::models::FormattedEntry;

pub const HIGHLIGHT_CLIP_LABEL: &str = "lookup-highlight";
pub const HEADWORD_CLIP_LABEL: &str = "lookup-headword";
pub const CHARACTER_CLIP_LABEL: &str = "lookup-character";

/// One string a lookup offers to copy.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CopyTarget {
    /// Affordance / menu label (`"Copy highlight"`, `"Copy character"`, `"Copy word"`).
    pub label: String,
    /// `ClipDescription` label handed to the platform clipboard.
    pub clip_label: String,
    /// Exact string placed on the clipboard.
    pub value: String,
}

/// Mobile `LookupCopyTargets.targets`: the highlighted surface run and the
/// dictionary-form headword, highlight first. The headword is the top-ranked
/// entry's `term`; dropped when empty or identical to the highlight.
pub fn targets(surface_run: &str, max_len: usize, entries: &[FormattedEntry]) -> Vec<CopyTarget> {
    let mut out = Vec::new();
    let highlight: String = surface_run.chars().take(max_len).collect();
    if !highlight.is_empty() {
        out.push(CopyTarget {
            label: "Copy highlight".to_string(),
            clip_label: HIGHLIGHT_CLIP_LABEL.to_string(),
            value: highlight.clone(),
        });
    }
    if let Some(word) = headword(entries) {
        if !word.is_empty() && word != highlight {
            out.push(CopyTarget {
                label: "Copy word".to_string(),
                clip_label: HEADWORD_CLIP_LABEL.to_string(),
                value: word,
            });
        }
    }
    out
}

/// The dictionary-form term of the top-ranked entry, or `None` when absent.
pub fn headword(entries: &[FormattedEntry]) -> Option<String> {
    entries.first().map(|entry| entry.term.clone())
}

/// Confirmation shown after a copy: `<value> copied`.
pub fn copied_confirmation(value: &str) -> String {
    format!("{value} copied")
}

/// The headword target alone for the entry long-press. Never suppresses a
/// headword that equals the highlight; `None` only when there is no term.
pub fn headword_target(entries: &[FormattedEntry]) -> Option<CopyTarget> {
    entries.first().and_then(headword_target_for_entry)
}

/// Card-headword long-press: copy this entry's `term` (`Copy word`).
pub fn headword_target_for_entry(entry: &FormattedEntry) -> Option<CopyTarget> {
    if entry.term.is_empty() {
        return None;
    }
    Some(CopyTarget {
        label: "Copy word".to_string(),
        clip_label: HEADWORD_CLIP_LABEL.to_string(),
        value: entry.term.clone(),
    })
}

/// The neighbour-chip long-press menu: highlight, character, headword, in that
/// order, deduplicated against the highlight. The character is dropped when
/// identical to the highlight; the headword is kept even when equal to it.
pub fn neighbour_menu(
    surface_run: &str,
    max_len: usize,
    character: &str,
    entries: &[FormattedEntry],
) -> Vec<CopyTarget> {
    let mut out = Vec::new();
    let highlight: String = surface_run.chars().take(max_len).collect();
    if !highlight.is_empty() {
        out.push(CopyTarget {
            label: "Copy highlight".to_string(),
            clip_label: HIGHLIGHT_CLIP_LABEL.to_string(),
            value: highlight.clone(),
        });
    }
    if !character.is_empty() && character != highlight {
        out.push(CopyTarget {
            label: "Copy character".to_string(),
            clip_label: CHARACTER_CLIP_LABEL.to_string(),
            value: character.to_string(),
        });
    }
    if let Some(word) = headword(entries) {
        if !word.is_empty() {
            out.push(CopyTarget {
                label: "Copy word".to_string(),
                clip_label: HEADWORD_CLIP_LABEL.to_string(),
                value: word,
            });
        }
    }
    out
}

/// The whole neighbour menu string rules applied to one entry's candidates.
pub fn neighbour_menu_for_entry(
    surface_run: &str,
    max_len: usize,
    character: &str,
    entry: &FormattedEntry,
) -> Vec<CopyTarget> {
    neighbour_menu(surface_run, max_len, character, std::slice::from_ref(entry))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{
        DeinflectionChain, FormattedHeadword, FormattedReadingGroup,
    };

    fn entry(term: &str, reading: &str) -> FormattedEntry {
        FormattedEntry {
            term: term.to_string(),
            reading_groups: vec![FormattedReadingGroup {
                reading: reading.to_string(),
                headwords: vec![FormattedHeadword {
                    kanji: term.to_string(),
                    onyomi: None,
                    kunyomi: None,
                }],
                sense_groups: vec![],
                is_kanji_entry: false,
                pitch_positions: vec![],
                render_senses: true,
            }],
            deinflection: None,
            dictionary_name: None,
            bookmark: None,
            bookmark_saved: false,
        }
    }

    #[test]
    fn deinflected_lookup_copies_surface_highlight_and_dict_form_headword() {
        let mut e = entry("食べる", "たべる");
        e.deinflection = Some(DeinflectionChain {
            surface: "食べた".to_string(),
            steps: vec!["past".to_string()],
        });
        let targets = targets("食べたかった", 3, &[e]);
        assert_eq!(
            targets.iter().map(|t| t.label.as_str()).collect::<Vec<_>>(),
            vec!["Copy highlight", "Copy word"]
        );
        assert_eq!(targets[0].value, "食べた");
        assert_eq!(targets[1].value, "食べる");
        assert_eq!(targets[0].clip_label, "lookup-highlight");
        assert_eq!(targets[1].clip_label, "lookup-headword");
    }

    #[test]
    fn headword_is_the_raw_dict_form_term_without_the_reading() {
        let targets = targets("にほんじん", 5, &[entry("日本人", "にほんじん")]);
        assert_eq!(
            targets.iter().find(|t| t.label == "Copy highlight").unwrap().value,
            "にほんじん"
        );
        let word = targets.iter().find(|t| t.label == "Copy word").unwrap();
        assert_eq!(word.value, "日本人");
        assert!(!word.value.contains("にほんじん"));
    }

    #[test]
    fn direct_match_offers_one_button_when_headword_equals_highlight() {
        let targets = targets("日本人", 3, &[entry("日本人", "にほんじん")]);
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].label, "Copy highlight");
        assert_eq!(targets[0].value, "日本人");
    }

    #[test]
    fn no_entries_offers_only_the_highlight() {
        let targets = targets("読んだ", 2, &[]);
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].value, "読ん");
        assert_eq!(targets[0].label, "Copy highlight");
    }

    #[test]
    fn max_len_zero_is_capped_at_the_run_length_not_overrun() {
        assert_eq!(targets("食べた", 99, &[])[0].value, "食べた");
        assert!(targets("食べた", 0, &[]).is_empty());
    }

    #[test]
    fn no_targets_when_nothing_to_copy() {
        assert!(targets("", 0, &[]).is_empty());
        assert_eq!(headword(&[]), None);
    }

    #[test]
    fn neighbour_menu_offers_highlight_character_and_headword_in_that_order() {
        let menu = neighbour_menu("食べたかった", 3, "食", &[entry("食べる", "たべる")]);
        assert_eq!(
            menu.iter().map(|t| t.label.as_str()).collect::<Vec<_>>(),
            vec!["Copy highlight", "Copy character", "Copy word"]
        );
        assert_eq!(
            menu.iter().map(|t| t.value.as_str()).collect::<Vec<_>>(),
            vec!["食べた", "食", "食べる"]
        );
        assert_eq!(
            menu.iter().map(|t| t.clip_label.as_str()).collect::<Vec<_>>(),
            vec!["lookup-highlight", "lookup-character", "lookup-headword"]
        );
    }

    #[test]
    fn neighbour_menu_drops_the_character_when_it_is_the_whole_highlight() {
        let menu = neighbour_menu("食", 1, "食", &[]);
        assert_eq!(menu.len(), 1);
        assert_eq!(menu[0].label, "Copy highlight");
    }

    #[test]
    fn neighbour_menu_keeps_the_character_when_the_highlight_is_longer() {
        let menu = neighbour_menu("食べた", 2, "べ", &[]);
        assert_eq!(
            menu.iter().map(|t| t.label.as_str()).collect::<Vec<_>>(),
            vec!["Copy highlight", "Copy character"]
        );
        assert_eq!(
            menu.iter().map(|t| t.value.as_str()).collect::<Vec<_>>(),
            vec!["食べ", "べ"]
        );
    }

    #[test]
    fn neighbour_menu_empty_when_nothing_to_copy() {
        assert!(neighbour_menu("", 0, "", &[]).is_empty());
    }

    #[test]
    fn neighbour_menu_keeps_the_headword_even_when_it_equals_the_highlight() {
        let menu = neighbour_menu("読んだ", 2, "読", &[entry("読ん", "よん")]);
        assert_eq!(
            menu.iter().map(|t| t.label.as_str()).collect::<Vec<_>>(),
            vec!["Copy highlight", "Copy character", "Copy word"]
        );
        assert_eq!(menu.last().unwrap().value, "読ん");
    }

    #[test]
    fn headword_target_keeps_the_dict_form_for_a_deinflected_entry() {
        let target = headword_target(&[entry("食べる", "たべる")]).unwrap();
        assert_eq!(target.value, "食べる");
        assert_eq!(target.label, "Copy word");
        assert_eq!(target.clip_label, "lookup-headword");
    }

    #[test]
    fn headword_target_is_absent_when_the_entry_has_no_term() {
        assert!(headword_target(&[]).is_none());
        assert!(headword_target(&[entry("", "")]).is_none());
        assert!(headword_target_for_entry(&entry("", "")).is_none());
    }

    #[test]
    fn the_confirmation_leads_with_the_copied_string() {
        assert_eq!(copied_confirmation("食べる"), "食べる copied");
        assert_eq!(copied_confirmation("食べた"), "食べた copied");
        let text = copied_confirmation("食");
        assert!(text.starts_with("食"));
        assert!(!text.contains("Copied"));
        assert!(!text.contains(':'));
    }

    #[test]
    fn the_menu_says_copy_not_save() {
        let menu = neighbour_menu("食べた", 2, "べ", &[entry("食べる", "たべる")]);
        assert!(menu.iter().all(|t| t.label.starts_with("Copy ")));
        assert!(menu.iter().all(|t| !t.label.contains("Save")));
    }
}
