//! Shared lookup sheet / panel.
//!
//! Ports the mobile lookup header (alternatives button, title/word, loading
//! caption, copy, close) and body states, with a [`SheetStyle`] seam so the
//! desktop viewer can use a side column while mobile keeps the animated bottom
//! or top sheet. The panel is keyed by `(line, char)` so switching to another
//! character remounts and replays the enter transition.

use rune::tok::Theme;
use rune::{
    col, row, text, El, ScrollSpec, Transition, Tx, TxHandler,
};
use serde::{Deserialize, Serialize};

use crate::action::{ActionSink, OverlayAction};
use crate::entry::{self, EntryOptions, UiEntry};
use crate::theme::{self, radius, space, typography, SheetStyle};
use crate::widgets;

/// Serde-friendly lookup panel model (mobile JSON shape).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct LookupPanelModel {
    pub line: usize,
    pub char: usize,
    pub word: String,
    pub loading: bool,
    pub entries: Vec<UiEntry>,
    /// Show pitch accent lines in entry cards.
    pub show_pitch: bool,
    /// Show bookmark stars in entry cards.
    pub show_bookmark: bool,
    /// Header alternatives button.
    pub show_alternatives: bool,
    /// Header copy button.
    pub show_copy: bool,
    /// Header close button.
    pub show_close: bool,
}

impl Default for LookupPanelModel {
    fn default() -> Self {
        Self {
            line: 0,
            char: 0,
            word: String::new(),
            loading: false,
            entries: Vec::new(),
            show_pitch: true,
            show_bookmark: true,
            show_alternatives: true,
            show_copy: true,
            show_close: true,
        }
    }
}

impl LookupPanelModel {
    /// Header title: searched word, or the loading/empty caption.
    pub fn title(&self) -> String {
        if self.word.is_empty() {
            if self.loading {
                "Looking up…".to_string()
            } else {
                "No results".to_string()
            }
        } else {
            self.word.clone()
        }
    }

    /// Text the header copy button copies: the highlighted surface word, or
    /// the first entry's term as a fallback.
    pub fn copy_text(&self) -> String {
        if !self.word.is_empty() {
            self.word.clone()
        } else {
            self.entries
                .first()
                .map(|e| e.term.clone())
                .unwrap_or_default()
        }
    }

    /// Build from core `FormattedEntry` values (desktop integration helper).
    pub fn from_formatted(
        line: usize,
        char: usize,
        word: impl Into<String>,
        loading: bool,
        entries: &[jpdict_core::models::FormattedEntry],
    ) -> Self {
        Self {
            line,
            char,
            word: word.into(),
            loading,
            entries: entries.iter().map(UiEntry::from).collect(),
            ..Default::default()
        }
    }
}

/// Placement / sizing inputs supplied by the host layout.
#[derive(Clone, Debug)]
pub struct PanelPlacement {
    pub style: SheetStyle,
    /// Sheet height (points) for BottomSheet; panel height for SideColumn.
    pub panel_h: f32,
    /// Whether the sheet is anchored to the top edge.
    pub at_top: bool,
    pub top_pin: Option<f32>,
    pub bottom_pin: Option<f32>,
    pub left_pin: Option<f32>,
    pub right_pin: Option<f32>,
    /// Width for SideColumn (defaults to 300 logical points).
    pub width: Option<f32>,
    /// Text width available inside entry cards.
    pub content_width: Option<f32>,
    /// Optional scroll view key (desktop preserves `dict_scroll`).
    pub scroll_key: Option<String>,
}

impl PanelPlacement {
    /// Mobile bottom/top sheet placement.
    pub fn sheet(panel_h: f32, at_top: bool, top_pin: Option<f32>, bottom_pin: Option<f32>) -> Self {
        Self {
            style: SheetStyle::BottomSheet,
            panel_h,
            at_top,
            top_pin,
            bottom_pin,
            left_pin: None,
            right_pin: None,
            width: None,
            content_width: None,
            scroll_key: None,
        }
    }

    /// Desktop side-column placement.
    pub fn side_column(width: f32, height: f32, right: bool) -> Self {
        Self {
            style: SheetStyle::SideColumn { right },
            panel_h: height,
            at_top: true,
            top_pin: None,
            bottom_pin: None,
            left_pin: None,
            right_pin: None,
            width: Some(width),
            content_width: Some((width - space::MD * 2.0).max(1.0)),
            scroll_key: Some("dict_scroll".to_string()),
        }
    }

    pub fn with_pins(
        mut self,
        left: Option<f32>,
        top: Option<f32>,
        right: Option<f32>,
        bottom: Option<f32>,
    ) -> Self {
        self.left_pin = left;
        self.top_pin = top;
        self.right_pin = right;
        self.bottom_pin = bottom;
        self
    }
}

impl Default for PanelPlacement {
    fn default() -> Self {
        Self::sheet(300.0, false, None, Some(0.0))
    }
}

/// Render the lookup sheet/panel.
pub fn lookup_panel(
    model: &LookupPanelModel,
    theme: &Theme,
    layout: &PanelPlacement,
    actions: &ActionSink<OverlayAction>,
) -> El {
    let show_loading_caption = model.loading && !model.word.is_empty();
    let mut header = row().w_full().items_center().gap(space::SM);
    if model.show_alternatives {
        let line = model.line;
        let char = model.char;
        let sink = actions.clone();
        header = header.child(
            widgets::circle_button(
                "候",
                "Alternatives",
                theme::sheet::HEADER_BUTTON,
                theme,
                move || sink.emit(OverlayAction::Alternatives { line, char }),
            )
            .key(format!("lookup-alternatives-{}-{}", model.line, model.char)),
        );
    }
    header = header.child(
        text(model.title())
            .font(typography::SHEET_TITLE)
            .color(theme.text)
            .grow(1.0)
            .wrap(),
    );
    if show_loading_caption {
        header = header.child(
            text("Looking up…")
                .font(typography::SECTION)
                .color(theme.text_secondary),
        );
    }
    if model.show_copy {
        let copy_text = model.copy_text();
        let sink = actions.clone();
        header = header.child(
            widgets::circle_button(
                "⧉",
                "Copy",
                theme::sheet::HEADER_BUTTON,
                theme,
                move || {
                    sink.emit(OverlayAction::Copy {
                        text: copy_text.clone(),
                        label: Some("Word".to_string()),
                    })
                },
            )
            .key("lookup-copy"),
        );
    }
    if model.show_close {
        let sink = actions.clone();
        header = header.child(
            widgets::circle_button(
                "×",
                "Close",
                theme::sheet::HEADER_BUTTON,
                theme,
                move || sink.emit(OverlayAction::ClosePanel),
            )
            .key("lookup-close"),
        );
    }

    let entry_opts = EntryOptions {
        show_pitch: model.show_pitch,
        show_bookmark: model.show_bookmark,
        bookmark_saved: false,
        bookmark_key: None,
        text_width: (layout
            .content_width
            .unwrap_or(theme::sheet::DESCRIPTION_WIDTH)
            - entry::ENTRY_CARD_PADDING * 2.0)
            .max(1.0),
        show_copy_actions: true,
    };

    let mut content = col().w_full().gap(space::SM);
    if model.entries.is_empty() {
        if !model.loading {
            content = content.child(
                text("No results found")
                    .font(typography::BODY)
                    .color(theme.text_secondary)
                    .w_full()
                    .wrap()
                    .key("lookup-empty"),
            );
        }
    } else {
        for (index, entry) in model.entries.iter().enumerate() {
            let mut opts = entry_opts.clone();
            opts.bookmark_saved = entry.bookmark_saved;
            content = content.child(
                entry::entry_card_ui(entry, theme, &opts, actions)
                    .key(format!("lookup-entry-{}", index)),
            );
        }
    }

    let scroll_key = layout
        .scroll_key
        .clone()
        .unwrap_or_else(|| "dictionary-scroll".to_string());
    let body = col()
        .key(scroll_key)
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .child(content);

    let panel_key = format!("dictionary-panel-{}-{}", model.line, model.char);
    let mut panel = col()
        .key(panel_key)
        .padding(theme::sheet::PADDING)
        .gap(theme::sheet::GAP)
        .fill(theme.card)
        .child(header)
        .child(body)
        .on_press(TxHandler::any(|_tx: &mut Tx| {}));

    match layout.style {
        SheetStyle::BottomSheet => {
            let h = layout.panel_h.max(1.0);
            panel = panel
                .pin(None, layout.top_pin, None, layout.bottom_pin)
                .w_full()
                .h(h)
                .radius(radius::SHEET)
                .transition(
                    Transition::offset(
                        0.0,
                        if layout.at_top {
                            -theme::sheet::TRANSITION_OFFSET
                        } else {
                            theme::sheet::TRANSITION_OFFSET
                        },
                    )
                    .combined(Transition::opacity()),
                )
                .instant_changes();
        }
        SheetStyle::SideColumn { .. } => {
            let w = layout
                .width
                .unwrap_or(theme::sheet::SIDE_COLUMN_WIDTH);
            panel = panel.w(w).h(layout.panel_h.max(1.0)).radius(0.0);
            if layout.left_pin.is_some()
                || layout.top_pin.is_some()
                || layout.right_pin.is_some()
                || layout.bottom_pin.is_some()
            {
                panel = panel.pin(
                    layout.left_pin,
                    layout.top_pin,
                    layout.right_pin,
                    layout.bottom_pin,
                );
            }
        }
    }
    panel
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entry::UiEntry;
    use crate::theme::SheetStyle;

    fn sample_lookup() -> LookupPanelModel {
        LookupPanelModel {
            line: 2,
            char: 3,
            word: "食べる".into(),
            entries: vec![UiEntry {
                term: "食べる".into(),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn title_and_copy_text_rules() {
        let mut m = sample_lookup();
        assert_eq!(m.title(), "食べる");
        assert_eq!(m.copy_text(), "食べる");
        m.word.clear();
        assert_eq!(m.title(), "No results");
        assert_eq!(m.copy_text(), "食べる");
        m.loading = true;
        assert_eq!(m.title(), "Looking up…");
        m.entries.clear();
        assert_eq!(m.copy_text(), "");
    }

    struct LookupState {
        model: LookupPanelModel,
        theme: Theme,
        actions: ActionSink<OverlayAction>,
    }

    fn lookup_view(s: &LookupState, _cx: &mut rune::Cx<LookupState>) -> El {
        col().w(411.0).h(600.0).child(lookup_panel(
            &s.model,
            &s.theme,
            &PanelPlacement::sheet(300.0, false, None, Some(0.0)),
            &s.actions,
        ))
    }

    #[test]
    fn example_text_stays_inside_card_with_bundled_font() {
        use crate::entry::UiEntry;
        use jpdict_core::models::{
            DefinitionNode, ExampleNode, FormattedEntry, FormattedHeadword,
            FormattedReadingGroup, FormattedSense, FormattedSenseGroup,
        };
        let long_jp = "これはとても長い例文で、辞書の例文ボックスの中で折り返されなければなりません。".repeat(2);
        let entry = FormattedEntry {
            term: "食べる".into(),
            reading_groups: vec![FormattedReadingGroup {
                reading: "たべる".into(),
                headwords: vec![FormattedHeadword {
                    kanji: "食べる".into(),
                    onyomi: None,
                    kunyomi: None,
                }],
                sense_groups: vec![FormattedSenseGroup {
                    tags: vec![],
                    senses: vec![FormattedSense {
                        index: 1,
                        nodes: vec![
                            DefinitionNode::Text("to eat".into()),
                            DefinitionNode::Example(ExampleNode {
                                japanese: None,
                                english: None,
                                content: vec![],
                                parts: vec![vec![DefinitionNode::Text(long_jp.clone())]],
                            }),
                        ],
                    }],
                    is_forms: false,
                    header: vec![],
                    trailing: vec![],
                }],
                is_kanji_entry: false,
                pitch_positions: vec![],
                render_senses: true,
            }],
            deinflection: None,
            dictionary_name: Some("Jitendex".into()),
            bookmark: None,
            bookmark_saved: false,
        };
        let mut model = sample_lookup();
        model.entries = vec![UiEntry::from(&entry)];
        struct S {
            model: LookupPanelModel,
            theme: Theme,
            actions: ActionSink<OverlayAction>,
        }
        fn view(s: &S, _cx: &mut rune::Cx<S>) -> El {
            col().w(411.0).h(600.0).child(lookup_panel(
                &s.model,
                &s.theme,
                &PanelPlacement {
                    style: SheetStyle::BottomSheet,
                    panel_h: 300.0,
                    at_top: false,
                    top_pin: None,
                    bottom_pin: Some(0.0),
                    left_pin: None,
                    right_pin: None,
                    width: None,
                    content_width: Some(387.0),
                    scroll_key: None,
                },
                &s.actions,
            ))
        }
        let (sink, _q) = ActionSink::queue();
        let mut rt = rune::Runtime::new(
            S {
                model,
                theme: theme::overlay_theme(),
                actions: sink,
            },
            view,
            (411.0, 914.0),
            rune::Env::new(true, 1.0),
        );
        let families = rt.add_static_font(crate::fonts::SANS_FONT);
        rt.set_font_families(&families[0], &families[0]);
        rt.frame(0.0);
        // Panel: x 0..411, padding 12; entry card padding 10; example box body
        // starts after the "1. " column and pads 8 on each side.
        let mut max_right = 0.0f32;
        for e in rt.elements() {
            if let Some(text) = &e.text {
                if text.contains("これは") || text.contains("折り返") {
                    max_right = max_right.max(e.rect[0] + e.rect[2]);
                }
            }
        }
        assert!(max_right > 0.0, "example text was not rendered");
        assert!(
            max_right <= 389.0,
            "example text overflows the entry card (right={max_right})"
        );
    }

    #[test]
    fn lookup_panel_lays_out_and_header_actions_emit() {
        let (sink, queue) = ActionSink::queue();
        let state = LookupState {
            model: sample_lookup(),
            theme: theme::overlay_theme(),
            actions: sink,
        };
        let mut rt = rune::Runtime::new(
            state,
            lookup_view,
            (411.0, 600.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("dictionary-panel-2-3").is_some());
        rt.click("lookup-alternatives-2-3");
        rt.click("lookup-copy");
        rt.click("lookup-close");
        assert_eq!(
            queue.take(),
            vec![
                OverlayAction::Alternatives { line: 2, char: 3 },
                OverlayAction::Copy {
                    text: "食べる".into(),
                    label: Some("Word".into())
                },
                OverlayAction::ClosePanel,
            ]
        );
    }

    #[test]
    fn lookup_panel_empty_and_side_column() {
        let (sink, _queue) = ActionSink::queue();
        let model = LookupPanelModel {
            loading: false,
            ..Default::default()
        };
        let state = LookupState {
            model,
            theme: theme::overlay_theme(),
            actions: sink,
        };
        fn side_view(s: &LookupState, _cx: &mut rune::Cx<LookupState>) -> El {
            col().w(800.0).h(600.0).child(lookup_panel(
                &s.model,
                &s.theme,
                &PanelPlacement {
                    style: SheetStyle::SideColumn { right: true },
                    ..PanelPlacement::side_column(300.0, 600.0, true)
                },
                &s.actions,
            ))
        }
        let mut rt = rune::Runtime::new(
            state,
            side_view,
            (800.0, 600.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("lookup-empty").is_some());
    }
}
