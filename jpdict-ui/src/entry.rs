//! Rich `FormattedEntry` / `UiEntry` card renderer.
//!
//! Ported from the desktop viewer's dictionary column (`entry_view`,
//! `headword_block`, ruby, pitch line, sense groups, inline flow with kinsoku
//! wrapping, example boxes, tables, citations) and restyled with the shared
//! mobile theme tokens. `UiEntry` is the serde-friendly node model mobile can
//! deserialize without flattening the entry to strings; `entry_view` keeps a
//! direct `FormattedEntry` API for the desktop viewer.

use rune::tok::Theme;
use rune::{
    col, el, row, text, El, PointerHandler, TextStyle,
};
use serde::{Deserialize, Serialize};

use jpdict_core::models::{
    DefinitionNode, DeinflectionChain, ExampleNode, FormattedEntry, FormattedHeadword,
    FormattedReadingGroup, FormattedSense, FormattedSenseGroup,
};
use jpdict_core::util::japanese;

use crate::action::{ActionSink, OverlayAction};
use crate::theme::{self, radius, typography};
use crate::widgets;

// ---------------------------------------------------------------------------
// Serde-friendly UI entry model
// ---------------------------------------------------------------------------

/// Serde-friendly example box model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UiExample {
    pub japanese: Option<String>,
    pub english: Option<String>,
    pub content: Vec<UiNode>,
    pub parts: Vec<Vec<UiNode>>,
}

/// Serde-friendly structured-content node model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum UiNode {
    Text { text: String },
    Ruby { term: String, reading: String },
    Tag { text: String },
    Citation { text: String },
    Example { example: UiExample },
    ListBlock {
        items: Vec<Vec<UiNode>>,
        #[serde(default)]
        list_type: Option<String>,
    },
    Table { rows: Vec<Vec<Vec<UiNode>>> },
    Group {
        nodes: Vec<UiNode>,
        #[serde(default)]
        is_inline: bool,
    },
}

impl From<&DefinitionNode> for UiNode {
    fn from(node: &DefinitionNode) -> Self {
        match node {
            DefinitionNode::Text(text) => UiNode::Text { text: text.clone() },
            DefinitionNode::Ruby { term, reading } => UiNode::Ruby {
                term: term.clone(),
                reading: reading.clone(),
            },
            DefinitionNode::Tag { text } => UiNode::Tag { text: text.clone() },
            DefinitionNode::Citation(text) => UiNode::Citation { text: text.clone() },
            DefinitionNode::Example(ExampleNode {
                japanese,
                english,
                content,
                parts,
            }) => UiNode::Example {
                example: UiExample {
                    japanese: japanese.clone(),
                    english: english.clone(),
                    content: content.iter().map(UiNode::from).collect(),
                    parts: parts
                        .iter()
                        .map(|p| p.iter().map(UiNode::from).collect())
                        .collect(),
                },
            },
            DefinitionNode::ListBlock { items, list_type } => UiNode::ListBlock {
                items: items
                    .iter()
                    .map(|item| item.iter().map(UiNode::from).collect())
                    .collect(),
                list_type: list_type.clone(),
            },
            DefinitionNode::Table { rows } => UiNode::Table {
                rows: rows
                    .iter()
                    .map(|r| {
                        r.iter()
                            .map(|cell| cell.iter().map(UiNode::from).collect())
                            .collect()
                    })
                    .collect(),
            },
            DefinitionNode::Group { nodes, is_inline } => UiNode::Group {
                nodes: nodes.iter().map(UiNode::from).collect(),
                is_inline: *is_inline,
            },
        }
    }
}

/// Serde-friendly headword model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UiHeadword {
    pub kanji: String,
    pub onyomi: Option<String>,
    pub kunyomi: Option<String>,
}

/// Serde-friendly numbered sense.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UiSense {
    pub index: usize,
    pub nodes: Vec<UiNode>,
}

/// Serde-friendly sense group (tags/header/senses/trailing).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UiSenseGroup {
    pub tags: Vec<String>,
    pub senses: Vec<UiSense>,
    pub is_forms: bool,
    pub header: Vec<UiNode>,
    pub trailing: Vec<UiNode>,
}

/// Serde-friendly reading group.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UiReadingGroup {
    pub reading: String,
    pub headwords: Vec<UiHeadword>,
    pub sense_groups: Vec<UiSenseGroup>,
    pub is_kanji_entry: bool,
    pub pitch_positions: Vec<i32>,
    pub render_senses: bool,
}

impl Default for UiReadingGroup {
    fn default() -> Self {
        Self {
            reading: String::new(),
            headwords: Vec::new(),
            sense_groups: Vec::new(),
            is_kanji_entry: false,
            pitch_positions: Vec::new(),
            render_senses: true,
        }
    }
}

/// Serde-friendly deinflection chain.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UiDeinflectionChain {
    pub surface: String,
    pub steps: Vec<String>,
}

/// Serde-friendly bookmark candidate identity.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UiBookmarkCandidate {
    pub kanji: String,
    pub reading: String,
    pub dictionary_name: String,
    pub definitions_text: String,
}

impl UiBookmarkCandidate {
    /// Shared bookmark identity key (`kanji｜reading｜dictionary`).
    pub fn key(&self) -> String {
        format!("{}｜{}｜{}", self.kanji, self.reading, self.dictionary_name)
    }
}

/// Serde-friendly full dictionary entry model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UiEntry {
    pub term: String,
    pub reading_groups: Vec<UiReadingGroup>,
    pub deinflection: Option<UiDeinflectionChain>,
    pub dictionary_name: Option<String>,
    pub bookmark: Option<UiBookmarkCandidate>,
    pub bookmark_saved: bool,
}

impl From<&FormattedEntry> for UiEntry {
    fn from(entry: &FormattedEntry) -> Self {
        Self {
            term: entry.term.clone(),
            reading_groups: entry
                .reading_groups
                .iter()
                .map(|g: &FormattedReadingGroup| UiReadingGroup {
                    reading: g.reading.clone(),
                    headwords: g
                        .headwords
                        .iter()
                        .map(|h: &FormattedHeadword| UiHeadword {
                            kanji: h.kanji.clone(),
                            onyomi: h.onyomi.clone(),
                            kunyomi: h.kunyomi.clone(),
                        })
                        .collect(),
                    sense_groups: g
                        .sense_groups
                        .iter()
                        .map(|sg: &FormattedSenseGroup| UiSenseGroup {
                            tags: sg.tags.clone(),
                            senses: sg
                                .senses
                                .iter()
                                .map(|s: &FormattedSense| UiSense {
                                    index: s.index,
                                    nodes: s.nodes.iter().map(UiNode::from).collect(),
                                })
                                .collect(),
                            is_forms: sg.is_forms,
                            header: sg.header.iter().map(UiNode::from).collect(),
                            trailing: sg.trailing.iter().map(UiNode::from).collect(),
                        })
                        .collect(),
                    is_kanji_entry: g.is_kanji_entry,
                    pitch_positions: g.pitch_positions.clone(),
                    render_senses: g.render_senses,
                })
                .collect(),
            deinflection: entry.deinflection.as_ref().map(|c: &DeinflectionChain| {
                UiDeinflectionChain {
                    surface: c.surface.clone(),
                    steps: c.steps.clone(),
                }
            }),
            dictionary_name: entry.dictionary_name.clone(),
            bookmark: entry.bookmark.as_ref().map(|b| UiBookmarkCandidate {
                kanji: b.kanji.clone(),
                reading: b.reading.clone(),
                dictionary_name: b.dictionary_name.clone(),
                definitions_text: b.definitions_text.clone(),
            }),
            bookmark_saved: entry.bookmark_saved,
        }
    }
}

/// Convert a core `FormattedEntry` into the serde UI model.
pub fn ui_entry_from_formatted(entry: &FormattedEntry) -> UiEntry {
    UiEntry::from(entry)
}

// ---------------------------------------------------------------------------
// Entry options
// ---------------------------------------------------------------------------

/// Rendering options for an entry card.
#[derive(Clone, Debug)]
pub struct EntryOptions {
    /// Show the pitch-accent line when pitch positions exist.
    pub show_pitch: bool,
    /// Show the bookmark star when a bookmark key/candidate exists.
    pub show_bookmark: bool,
    /// Whether the bookmark is currently saved (`★` vs `☆`).
    pub bookmark_saved: bool,
    /// Explicit bookmark identity key; falls back to `UiEntry::bookmark.key()`.
    pub bookmark_key: Option<String>,
    /// Width available to the definition flow in points.
    pub text_width: f32,
    /// Enable long-press copy actions on headwords.
    pub show_copy_actions: bool,
}

impl Default for EntryOptions {
    fn default() -> Self {
        Self {
            show_pitch: true,
            show_bookmark: true,
            bookmark_saved: false,
            bookmark_key: None,
            text_width: theme::sheet::DESCRIPTION_WIDTH,
            show_copy_actions: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Pure inline-flow helpers
// ---------------------------------------------------------------------------

/// Horizontal padding inside an entry card (each side).
pub const ENTRY_CARD_PADDING: f32 = 10.0;

/// Body text size in definitions/examples and the ruby size that sits above it.
pub const DEF_TEXT_SIZE: f32 = 15.0;
pub const DEF_RUBY_SIZE: f32 = 9.0;

/// Advance estimate for one character at `size`: ASCII/halfwidth kana are half
/// an em (the shared rule), fullwidth ideographs are one em.
pub fn inline_char_width(ch: char, size: f32) -> f32 {
    if ch == '\u{3000}' {
        size
    } else if japanese::is_half_width(ch) {
        size * 0.5
    } else {
        size
    }
}

/// Estimated text advance at `size`.
pub fn inline_text_width(text: &str, size: f32) -> f32 {
    text.chars().map(|c| inline_char_width(c, size)).sum()
}

/// Japanese line-start prohibition (kinsoku): these may not begin a line.
pub fn must_not_start_line(ch: char) -> bool {
    matches!(
        ch,
        '、' | '。'
            | '，'
            | '．'
            | '！'
            | '？'
            | '：'
            | '；'
            | '）'
            | ')'
            | '］'
            | ']'
            | '｝'
            | '}'
            | '」'
            | '』'
            | '〕'
            | '】'
            | '〉'
            | '》'
            | 'ー'
            | '々'
            | 'ぁ'
            | 'ぃ'
            | 'ぅ'
            | 'ぇ'
            | 'ぉ'
            | 'っ'
            | 'ゃ'
            | 'ゅ'
            | 'ょ'
            | 'ゎ'
            | 'ァ'
            | 'ィ'
            | 'ゥ'
            | 'ェ'
            | 'ォ'
            | 'ッ'
            | 'ャ'
            | 'ュ'
            | 'ョ'
            | 'ヮ'
            | 'ヽ'
            | 'ヾ'
            | 'ゝ'
            | 'ゞ'
    )
}

/// Atomic inline cell for the definition flow layout.
#[derive(Clone, Debug, PartialEq)]
pub enum InlineCell {
    Char(char),
    Ruby {
        term: String,
        reading: String,
        width: f32,
    },
    Tag {
        text: String,
        width: f32,
    },
}

/// Width of one atomic inline cell.
pub fn inline_cell_width(cell: &InlineCell) -> f32 {
    match cell {
        InlineCell::Char(c) => inline_char_width(*c, DEF_TEXT_SIZE),
        InlineCell::Ruby { width, .. } | InlineCell::Tag { width, .. } => *width,
    }
}

/// Flatten inline nodes to cells.
pub fn inline_cells(nodes: &[UiNode]) -> Vec<InlineCell> {
    let mut cells = Vec::new();
    for node in nodes {
        match node {
            UiNode::Text { text } => cells.extend(text.chars().map(InlineCell::Char)),
            UiNode::Ruby { term, reading } => cells.push(InlineCell::Ruby {
                term: term.clone(),
                reading: reading.clone(),
                width: inline_text_width(term, DEF_TEXT_SIZE)
                    .max(inline_text_width(reading, DEF_RUBY_SIZE)),
            }),
            UiNode::Tag { text } => cells.push(InlineCell::Tag {
                text: text.clone(),
                width: inline_text_width(text, 10.0) + 12.0,
            }),
            _ => {}
        }
    }
    cells
}

/// Wrap inline cells to `width` points with CJK line-start prohibition and
/// ASCII word splitting.
pub fn wrap_inline_cells(cells: Vec<InlineCell>, width: f32) -> Vec<Vec<InlineCell>> {
    let avail = width.max(1.0);
    let mut lines: Vec<Vec<InlineCell>> = Vec::new();
    let mut line: Vec<InlineCell> = Vec::new();
    let mut used = 0.0f32;
    let line_width = |l: &[InlineCell]| l.iter().map(inline_cell_width).sum::<f32>();
    for cell in cells {
        let w = inline_cell_width(&cell);
        if line.is_empty() || used + w <= avail {
            line.push(cell);
            used += w;
            continue;
        }
        let mut split = line.len();
        while split > 0 {
            match &line[split - 1] {
                InlineCell::Char(c) if c.is_ascii_alphanumeric() => split -= 1,
                _ => break,
            }
        }
        let tail = if split > 0 && split < line.len() {
            line.split_off(split)
        } else {
            Vec::new()
        };
        let mut carry = None;
        if tail.is_empty() && line.len() >= 2 {
            if let InlineCell::Char(c) = &cell {
                if must_not_start_line(*c) {
                    carry = line.pop();
                }
            }
        }
        lines.push(std::mem::take(&mut line));
        line = tail;
        if let Some(c) = carry {
            line.push(c);
        }
        used = line_width(&line);
        line.push(cell);
        used += w;
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

/// Tag background colour for entry chips (single palette in `theme.rs`).
pub fn tag_color(tag: &str, theme: &Theme) -> rune::Color {
    let colors = theme::tag_colors(theme);
    if tag == "pos" || tag.starts_with('v') || tag == "adj-i" || tag == "adj-na" {
        colors.pos
    } else if tag == "n" || tag == "adv" || tag == "pn" {
        colors.noun
    } else if tag.starts_with("jlpt") || tag.starts_with("grade") || tag == "★" || tag == "meta" {
        colors.meta
    } else {
        colors.default
    }
}

// ---------------------------------------------------------------------------
// Render helpers
// ---------------------------------------------------------------------------

struct EntryCtx<'a> {
    theme: &'a Theme,
    opts: &'a EntryOptions,
    actions: &'a ActionSink<OverlayAction>,
}

impl<'a> EntryCtx<'a> {
    fn width(&self) -> f32 {
        self.opts.text_width.max(1.0)
    }

    fn primary(&self) -> rune::Color {
        self.theme.text
    }

    fn secondary(&self) -> rune::Color {
        self.theme.text_secondary
    }
}

/// Render a `FormattedEntry` (desktop-facing API).
pub fn entry_view(
    entry: &FormattedEntry,
    theme: &Theme,
    opts: &EntryOptions,
    actions: &ActionSink<OverlayAction>,
) -> El {
    let ui = UiEntry::from(entry);
    entry_view_ui(&ui, theme, opts, actions)
}

/// Render a `UiEntry` (serde/mobile-facing API).
pub fn entry_view_ui(
    entry: &UiEntry,
    theme: &Theme,
    opts: &EntryOptions,
    actions: &ActionSink<OverlayAction>,
) -> El {
    let ctx = EntryCtx {
        theme,
        opts,
        actions,
    };
    let mut entry_col = col().gap(4.0).w_full();

    if let Some(chain) = &entry.deinflection {
        entry_col = entry_col.child(deinflection_row(chain, &entry.term, &ctx));
    }

    // Bookmark star: saved (`★`) vs unsaved (`☆`). The key is the shared
    // bookmark candidate identity; desktop hosts can pass an explicit key.
    let bookmark_key = opts
        .bookmark_key
        .clone()
        .or_else(|| entry.bookmark.as_ref().map(UiBookmarkCandidate::key));
    if opts.show_bookmark {
        if let Some(key) = bookmark_key {
            let saved = opts.bookmark_saved || entry.bookmark_saved;
            let actions_sink = actions.clone();
            let key_for_press = key.clone();
            let star = if saved { "★" } else { "☆" };
            let label = if saved {
                "Remove bookmark"
            } else {
                "Bookmark"
            };
            let button = el()
                .key(format!("bookmark-{key}"))
                .role("button")
                .label(label)
                .size(30.0, 30.0)
                .radius(15.0)
                .fill(theme.control_off)
                .center()
                .on_press(rune::TxHandler::any(move |_tx: &mut rune::Tx| {
                    actions_sink.emit(OverlayAction::ToggleBookmark {
                        term: key_for_press.clone(),
                    });
                }))
                .child(
                    text(star)
                        .font(TextStyle::new(16.0, 500.0))
                        .color(if saved {
                            theme.text
                        } else {
                            theme.text_secondary
                        }),
                );
            entry_col = entry_col.child(row().w_full().justify_end().child(button));
        }
    }

    entry_col = entry_col.child(headword_block(entry, &ctx));

    let last_rendered = entry
        .reading_groups
        .iter()
        .rposition(|g| g.render_senses)
        .filter(|_| entry.dictionary_name.is_some());
    for (i, group) in entry.reading_groups.iter().enumerate() {
        if !group.render_senses {
            continue;
        }
        for sg in &group.sense_groups {
            entry_col = entry_col.child(sense_group(sg, &ctx));
        }
        if Some(i) == last_rendered {
            continue;
        }
        entry_col = entry_col.child(
            col()
                .py(10.0)
                .w_full()
                .child(el().w_full().h(1.0).fill(theme.separator)),
        );
    }

    if let Some(name) = &entry.dictionary_name {
        entry_col = entry_col.child(
            row()
                .w_full()
                .pt(4.0)
                .justify_end()
                .child(
                    text(name.clone())
                        .font(typography::ENTRY_META)
                        .color(theme.text_secondary),
                ),
        );
    }
    entry_col
}

/// Render an entry as a mobile-style card (`fill(t.bg)`, radius 10, padding 10).
pub fn entry_card(
    entry: &FormattedEntry,
    theme: &Theme,
    opts: &EntryOptions,
    actions: &ActionSink<OverlayAction>,
) -> El {
    let ui = UiEntry::from(entry);
    entry_card_ui(&ui, theme, opts, actions)
}

/// Render a `UiEntry` as a mobile-style entry card.
pub fn entry_card_ui(
    entry: &UiEntry,
    theme: &Theme,
    opts: &EntryOptions,
    actions: &ActionSink<OverlayAction>,
) -> El {
    col()
        .w_full()
        .gap(5.0)
        .padding(ENTRY_CARD_PADDING)
        .fill(theme.bg)
        .radius(10.0)
        .child(entry_view_ui(entry, theme, opts, actions))
}

fn deinflection_row(chain: &UiDeinflectionChain, term: &str, ctx: &EntryCtx<'_>) -> El {
    let mut r = row()
        .w_full()
        .gap(4.0)
        .center_y()
        .flex_wrap()
        .child(
            text(format!("{} → {}", chain.surface, term))
                .font(typography::ENTRY_META)
                .color(ctx.secondary()),
        );
    for step in &chain.steps {
        r = r.child(widgets::colored_tag_chip(
            step,
            tag_color(step, ctx.theme),
            theme::tag_colors(ctx.theme).text,
        ));
    }
    r
}

fn attach_copy_action(el: El, value: &str, ctx: &EntryCtx<'_>) -> El {
    if !ctx.opts.show_copy_actions || value.is_empty() {
        return el;
    }
    let actions = ctx.actions.clone();
    let value = value.to_string();
    el.on_long_press_handler(PointerHandler::any(move |_p, _tx| {
        actions.emit(OverlayAction::Copy {
            text: value.clone(),
            label: Some("Headword".to_string()),
        });
    }))
}

fn headword_block(entry: &UiEntry, ctx: &EntryCtx<'_>) -> El {
    let mut content = col().w_full().gap(2.0);

    let kanji_groups: Vec<&UiReadingGroup> = entry
        .reading_groups
        .iter()
        .filter(|g| g.is_kanji_entry)
        .collect();
    for group in kanji_groups {
        for hw in &group.headwords {
            let mut r = row().gap(10.0).center_y();
            r = r.child(attach_copy_action(
                text(hw.kanji.clone())
                    .font(typography::ENTRY_KANJI)
                    .color(ctx.primary()),
                &hw.kanji,
                ctx,
            ));
            let mut readings = col().gap(0.0);
            if let Some(k) = &hw.kunyomi {
                if !k.is_empty() {
                    readings = readings.child(kun_on_row("訓", &kana_list_text(k), ctx));
                }
            }
            if let Some(o) = &hw.onyomi {
                if !o.is_empty() {
                    readings = readings.child(kun_on_row("音", &kana_list_text(o), ctx));
                }
            }
            r = r.child(readings);
            content = content.child(r);
        }
    }

    let term_groups: Vec<&UiReadingGroup> = entry
        .reading_groups
        .iter()
        .filter(|g| !g.is_kanji_entry)
        .collect();
    if !term_groups.is_empty() {
        let pairs: Vec<(String, String)> = term_groups
            .iter()
            .flat_map(|g| {
                g.headwords
                    .iter()
                    .map(|h| (h.kanji.clone(), g.reading.clone()))
            })
            .collect();
        let reserve_ruby = pairs.iter().any(|(kanji, reading)| kanji != reading);
        let mut r = row().w_full().gap(2.0).items_end().flex_wrap();
        for (i, (kanji, reading)) in pairs.iter().enumerate() {
            r = r.child(attach_copy_action(
                ruby_view(kanji, reading, false, reserve_ruby, ctx),
                kanji,
                ctx,
            ));
            if i + 1 < pairs.len() {
                r = r.child(
                    text("、")
                        .font(TextStyle::new(24.0, 400.0))
                        .color(ctx.secondary()),
                );
            }
        }
        content = content.child(r);

        let items = pitch_items(entry, ctx.opts.show_pitch);
        if !items.is_empty() {
            content = content.child(pitch_line(&items, ctx));
        }
    }
    content
}

fn kana_list_text(raw: &str) -> String {
    japanese::split_kana_list(raw).join("、")
}

fn kun_on_row(label: &str, readings: &str, ctx: &EntryCtx<'_>) -> El {
    row()
        .gap(6.0)
        .center_y()
        .child(
            text(label.to_string())
                .font(typography::ENTRY_META)
                .color(ctx.secondary()),
        )
        .child(
            text(readings.to_string())
                .font(TextStyle::new(13.0, 400.0))
                .color(ctx.secondary()),
        )
}

fn pitch_items(entry: &UiEntry, show_pitch: bool) -> Vec<(String, Vec<i32>)> {
    if !show_pitch {
        return Vec::new();
    }
    entry
        .reading_groups
        .iter()
        .filter(|g| !g.is_kanji_entry && !g.pitch_positions.is_empty())
        .map(|g| (g.reading.clone(), g.pitch_positions.clone()))
        .collect()
}

fn pitch_line(items: &[(String, Vec<i32>)], ctx: &EntryCtx<'_>) -> El {
    let accent = ctx.primary();
    let plain = ctx.secondary();
    let mut r = row().w_full().gap(1.0).items_start().flex_wrap();
    for (i, (reading, positions)) in items.iter().enumerate() {
        let morae = japanese::morae_of(reading);
        if morae.is_empty() {
            continue;
        }
        if i > 0 {
            r = r.child(
                text("、")
                    .font(TextStyle::new(13.0, 400.0))
                    .color(plain),
            );
        }
        let position = positions.first().copied().unwrap_or(0);
        let contour = japanese::pitch_pattern(morae.len(), position);
        for (mora_index, mora) in morae.iter().enumerate() {
            let color = if contour.get(mora_index).copied().unwrap_or(false) {
                accent
            } else {
                plain
            };
            r = r.child(
                text(mora.clone())
                    .font(TextStyle::new(13.0, 400.0))
                    .color(color),
            );
        }
        if japanese::falls_beyond_word(morae.len(), position) {
            r = r.child(
                text("↓")
                    .font(TextStyle::new(9.0, 400.0))
                    .color(plain),
            );
        }
    }
    r
}

fn ruby_detail(is_mini: bool) -> (f32, f32, bool) {
    let style = jpdict_core::ruby_style::ruby_style(is_mini);
    (style.base_size, style.ruby_size, style.bold)
}

fn ruby_view(
    term: &str,
    reading: &str,
    is_mini: bool,
    reserve_ruby_space: bool,
    ctx: &EntryCtx<'_>,
) -> El {
    let (base_size, ruby_size, bold) = ruby_detail(is_mini);
    let base_color = ctx.primary();
    let tint = ctx.secondary();
    let base = |value: String| -> El {
        text(value)
            .font(TextStyle::new(base_size, if bold { 700.0 } else { 400.0 }))
            .color(base_color)
    };
    if term == reading {
        if !reserve_ruby_space {
            return base(term.to_string());
        }
        return col()
            .center()
            .gap(0.0)
            .child(
                text(" ")
                    .font(TextStyle::new(ruby_size, 400.0))
                    .color(tint),
            )
            .child(base(term.to_string()));
    }
    let segments = japanese::align_furigana(term, reading);
    let Some(segments) = segments else {
        return full_ruby_view(term, reading, is_mini, ctx);
    };
    if !segments.iter().any(|s| s.ruby.is_some()) {
        return full_ruby_view(term, reading, is_mini, ctx);
    }
    let mut r = row().items_end();
    for seg in segments {
        match seg.ruby {
            None => r = r.child(base(seg.base)),
            Some(ruby) => {
                r = r.child(
                    col()
                        .center()
                        .gap(0.0)
                        .child(
                            text(ruby)
                                .font(TextStyle::new(ruby_size, 400.0))
                                .color(tint),
                        )
                        .child(base(seg.base)),
                );
            }
        }
    }
    r
}

fn full_ruby_view(term: &str, reading: &str, is_mini: bool, ctx: &EntryCtx<'_>) -> El {
    let (base_size, ruby_size, bold) = ruby_detail(is_mini);
    col()
        .center()
        .gap(0.0)
        .child(
            text(reading.to_string())
                .font(TextStyle::new(ruby_size, 400.0))
                .color(ctx.secondary()),
        )
        .child(
            text(term.to_string())
                .font(TextStyle::new(base_size, if bold { 700.0 } else { 400.0 }))
                .color(ctx.primary()),
        )
}

fn sense_group(sg: &UiSenseGroup, ctx: &EntryCtx<'_>) -> El {
    let width = ctx.width();
    let mut content = col().gap(3.0).w_full();

    if !sg.tags.is_empty() {
        let mut tag_row = row().w_full().gap(3.0).center_y().pt(4.0).flex_wrap();
        for tag in &sg.tags {
            tag_row = tag_row.child(widgets::colored_tag_chip(
                tag,
                tag_color(tag, ctx.theme),
                theme::tag_colors(ctx.theme).text,
            ));
        }
        content = content.child(tag_row);
    }

    if !sg.header.is_empty() {
        content = content.child(render_definition(&sg.header, width, ctx).pt(2.0));
    }

    if sg.is_forms {
        for sense in &sg.senses {
            content = content.child(render_definition(&sense.nodes, width, ctx));
        }
    } else {
        for sense in &sg.senses {
            let body = render_definition(&sense.nodes, width - 20.0, ctx);
            content = content.child(
                row()
                    .w_full()
                    .gap(3.0)
                    .items_start()
                    .child(
                        text(format!("{}. ", sense.index))
                            .font(typography::ENTRY_BODY)
                            .color(ctx.primary()),
                    )
                    .child(el().grow(1.0).min_w(0.0).child(body)),
            );
        }
    }

    if !sg.trailing.is_empty() {
        content = content.child(render_definition(&sg.trailing, width, ctx).pb(2.0));
    }
    content
}

fn render_definition(nodes: &[UiNode], width: f32, ctx: &EntryCtx<'_>) -> El {
    let mut column = col().gap(2.0).w_full();
    let mut inline: Vec<UiNode> = Vec::new();
    for node in nodes {
        match node {
            UiNode::Text { .. } | UiNode::Ruby { .. } | UiNode::Tag { .. } => {
                inline.push(node.clone());
            }
            UiNode::Citation { text: value } => {
                column = flush_inline(column, &mut inline, width, ctx);
                column = column.child(
                    text(value.clone())
                        .font(typography::ENTRY_CITATION)
                        .color(ctx.secondary()),
                );
            }
            UiNode::Example { example } => {
                column = flush_inline(column, &mut inline, width, ctx);
                column = column.child(example_box(example, width, ctx));
            }
            UiNode::ListBlock { items, .. } => {
                column = flush_inline(column, &mut inline, width, ctx);
                let mut block = col().gap(3.0).padding(4.0).pl(2.0);
                for item in items {
                    block = block.child(render_definition(item, width - 8.0, ctx));
                }
                column = column.child(block);
            }
            UiNode::Table { rows } => {
                if !rows.is_empty() {
                    column = flush_inline(column, &mut inline, width, ctx);
                    column = column.child(definition_table(rows, width, ctx));
                }
            }
            UiNode::Group { nodes, is_inline } => {
                if *is_inline {
                    inline.extend(nodes.iter().cloned());
                } else {
                    column = flush_inline(column, &mut inline, width, ctx);
                    column = column.child(render_definition(nodes, width, ctx));
                }
            }
        }
    }
    flush_inline(column, &mut inline, width, ctx)
}

fn flush_inline(
    mut column: El,
    inline: &mut Vec<UiNode>,
    width: f32,
    ctx: &EntryCtx<'_>,
) -> El {
    if inline.is_empty() {
        return column;
    }
    let cells = inline_cells(inline);
    inline.clear();
    let mut flow = col().gap(2.0).w_full();
    for line in wrap_inline_cells(cells, width) {
        flow = flow.child(inline_line(line, ctx));
    }
    column = column.child(flow);
    column
}

fn inline_line(line: Vec<InlineCell>, ctx: &EntryCtx<'_>) -> El {
    let mut r = row().items_end();
    let mut run = String::new();
    let flush_run = |r: El, run: &mut String| {
        if run.is_empty() {
            r
        } else {
            r.child(
                text(std::mem::take(run))
                    .font(typography::ENTRY_BODY)
                    .color(ctx.primary()),
            )
        }
    };
    for cell in line {
        match cell {
            InlineCell::Char(c) => run.push(c),
            InlineCell::Ruby { term, reading, .. } => {
                r = flush_run(r, &mut run);
                r = r.child(ruby_view(&term, &reading, true, false, ctx));
            }
            InlineCell::Tag { text: tag, .. } => {
                r = flush_run(r, &mut run);
                r = r.child(widgets::colored_tag_chip(
                    &tag,
                    tag_color(&tag, ctx.theme),
                    theme::tag_colors(ctx.theme).text,
                ));
            }
        }
    }
    flush_run(r, &mut run)
}

fn example_box(example: &UiExample, width: f32, ctx: &EntryCtx<'_>) -> El {
    let mut inner = col().gap(3.0).w_full();
    if let Some(jp) = &example.japanese {
        inner = inner.child(
            text(jp.clone())
                .font(typography::ENTRY_EXAMPLE_JP)
                .color(ctx.primary())
                .wrap()
                .w_full(),
        );
        if let Some(en) = &example.english {
            inner = inner.child(
                text(en.clone())
                    .font(typography::ENTRY_EXAMPLE_EN)
                    .color(ctx.secondary())
                    .wrap()
                    .w_full(),
            );
        }
    } else if !example.parts.is_empty() {
        for part in &example.parts {
            inner = inner.child(render_definition(part, width - 16.0, ctx));
        }
    } else if !example.content.is_empty() {
        inner = inner.child(render_definition(&example.content, width - 16.0, ctx));
    }
    inner
        .w_full()
        .padding(8.0)
        .radius(radius::CHIP_ALT)
        .fill(ctx.theme.control_off)
        .border(1.0, ctx.theme.separator)
}

fn definition_table(rows: &[Vec<Vec<UiNode>>], width: f32, ctx: &EntryCtx<'_>) -> El {
    let border = ctx.theme.separator;
    let columns = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    let cell_width = if columns > 0 {
        (width - columns.saturating_sub(1) as f32) / columns as f32
    } else {
        width
    };
    let mut table = col().w_full().gap(0.0);
    for (row_index, cells) in rows.iter().enumerate() {
        let mut r = row().w_full().items_stretch();
        for column in 0..columns {
            if column > 0 {
                r = r.child(el().w(1.0).h_full().fill(border));
            }
            let mut cell = col().padding(4.0).px(6.0).w(cell_width);
            if let Some(nodes) = cells.get(column) {
                cell = cell.child(render_definition(nodes, cell_width - 12.0, ctx));
            }
            r = r.child(cell);
        }
        table = table.child(r);
        if row_index + 1 < rows.len() {
            table = table.child(el().w_full().h(1.0).fill(border));
        }
    }
    table
        .w_full()
        .radius(radius::CHIP_ALT)
        .fill(ctx.theme.control_off)
        .border(1.0, border)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry() -> FormattedEntry {
        FormattedEntry {
            term: "食べる".into(),
            reading_groups: vec![FormattedReadingGroup {
                reading: "たべる".into(),
                headwords: vec![FormattedHeadword {
                    kanji: "食べる".into(),
                    onyomi: None,
                    kunyomi: None,
                }],
                sense_groups: vec![FormattedSenseGroup {
                    tags: vec!["v1".into()],
                    senses: vec![FormattedSense {
                        index: 1,
                        nodes: vec![
                            DefinitionNode::Text("to eat; ".into()),
                            DefinitionNode::Ruby {
                                term: "食べる".into(),
                                reading: "たべる".into(),
                            },
                            DefinitionNode::Tag { text: "v1".into() },
                            DefinitionNode::Example(ExampleNode {
                                japanese: Some("ご飯を食べる。".into()),
                                english: Some("to eat a meal".into()),
                                ..Default::default()
                            }),
                        ],
                    }],
                    is_forms: false,
                    header: Vec::new(),
                    trailing: Vec::new(),
                }],
                is_kanji_entry: false,
                pitch_positions: vec![1],
                render_senses: true,
            }],
            deinflection: Some(DeinflectionChain {
                surface: "食べた".into(),
                steps: vec!["past".into()],
            }),
            dictionary_name: Some("Jitendex".into()),
            bookmark: None,
            bookmark_saved: false,
        }
    }

    #[test]
    fn ui_entry_round_trips_through_serde() {
        let ui = UiEntry::from(&sample_entry());
        let json = serde_json::to_string(&ui).unwrap();
        let back: UiEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(ui, back);
        // Mobile JSON field names are camelCase.
        assert!(json.contains("\"readingGroups\""));
        assert!(json.contains("\"renderSenses\""));
        assert!(json.contains("\"type\":\"ruby\""));
    }

    #[test]
    fn ui_entry_preserves_rich_nodes_from_formatted_entry() {
        let ui = UiEntry::from(&sample_entry());
        assert_eq!(ui.term, "食べる");
        assert_eq!(ui.reading_groups.len(), 1);
        let g = &ui.reading_groups[0];
        assert_eq!(g.pitch_positions, vec![1]);
        assert_eq!(g.sense_groups[0].tags, vec!["v1"]);
        assert!(matches!(g.sense_groups[0].senses[0].nodes[0], UiNode::Text { .. }));
        assert_eq!(
            ui.deinflection.as_ref().unwrap().steps,
            vec!["past".to_string()]
        );
    }

    #[test]
    fn wrap_inline_breaks_ascii_words_and_respects_kinsoku() {
        // "hello world" at 5 chars per line should break on word boundary.
        let cells: Vec<InlineCell> = "hello world".chars().map(InlineCell::Char).collect();
        let lines = wrap_inline_cells(cells, inline_char_width('a', DEF_TEXT_SIZE) * 5.0);
        assert!(lines.len() >= 2);
        let first: String = lines[0]
            .iter()
            .filter_map(|c| match c {
                InlineCell::Char(c) => Some(*c),
                _ => None,
            })
            .collect();
        assert_eq!(first, "hello");

        // Kinsoku: a trailing 。 must not begin the next line alone; the
        // preceding character is carried down with it.
        let cells: Vec<InlineCell> = "あいう。え".chars().map(InlineCell::Char).collect();
        let lines = wrap_inline_cells(cells, inline_char_width('あ', DEF_TEXT_SIZE) * 3.0);
        let first_count = lines[0].len();
        assert!(first_count <= 3);
        // The punctuation never starts a line.
        for line in &lines {
            if let Some(InlineCell::Char(c)) = line.first() {
                assert!(!must_not_start_line(*c), "line started with {c}");
            }
        }
    }

    #[test]
    fn inline_cells_measure_ruby_and_tag() {
        let nodes = vec![
            UiNode::Text { text: "ab".into() },
            UiNode::Ruby {
                term: "食".into(),
                reading: "た".into(),
            },
            UiNode::Tag { text: "v1".into() },
        ];
        let cells = inline_cells(&nodes);
        assert_eq!(cells.len(), 4);
        let w = cells.iter().map(inline_cell_width).sum::<f32>();
        assert!(w > 0.0);
    }

    struct EntryLayoutState {
        entry: FormattedEntry,
        theme: Theme,
        opts: EntryOptions,
        sink: ActionSink<OverlayAction>,
    }

    fn entry_layout_view(s: &EntryLayoutState, _cx: &mut rune::Cx<EntryLayoutState>) -> El {
        col()
            .w(300.0)
            .h(900.0)
            .padding(4.0)
            .child(entry_view(&s.entry, &s.theme, &s.opts, &s.sink))
    }

    #[test]
    fn dictionary_entry_lays_out() {
        let (sink, _queue) = ActionSink::queue();
        let opts = EntryOptions {
            bookmark_key: Some("食べる｜たべる｜Jitendex".into()),
            bookmark_saved: true,
            ..Default::default()
        };
        let mut rt = rune::Runtime::new(
            EntryLayoutState {
                entry: sample_entry(),
                theme: theme::overlay_theme(),
                opts,
                sink,
            },
            entry_layout_view,
            (300.0, 900.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("bookmark-食べる｜たべる｜Jitendex").is_some());
    }

    struct EntryCardState {
        ui: UiEntry,
        theme: Theme,
        opts: EntryOptions,
        sink: ActionSink<OverlayAction>,
    }

    fn entry_card_view(s: &EntryCardState, _cx: &mut rune::Cx<EntryCardState>) -> El {
        col()
            .w(320.0)
            .child(entry_card_ui(&s.ui, &s.theme, &s.opts, &s.sink))
    }

    #[test]
    fn entry_card_renders_ui_entry_with_bookmark_click() {
        let (sink, queue) = ActionSink::queue();
        let mut ui = UiEntry::from(&sample_entry());
        ui.bookmark = Some(UiBookmarkCandidate {
            kanji: "食べる".into(),
            reading: "たべる".into(),
            dictionary_name: "Jitendex".into(),
            definitions_text: "to eat".into(),
        });
        ui.bookmark_saved = false;
        let mut rt = rune::Runtime::new(
            EntryCardState {
                ui,
                theme: theme::overlay_theme(),
                opts: EntryOptions::default(),
                sink,
            },
            entry_card_view,
            (320.0, 900.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        let key = "bookmark-食べる｜たべる｜Jitendex";
        assert!(rt.find(key).is_some());
        rt.click(key);
        assert_eq!(
            queue.take(),
            vec![OverlayAction::ToggleBookmark {
                term: "食べる｜たべる｜Jitendex".into()
            }]
        );
    }
}
