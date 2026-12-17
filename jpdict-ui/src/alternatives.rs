//! Shared alternatives panel (candidate grid + preview column + manual input).
//!
//! Combines the mobile sheet layout (96 pt preview beside a right-aligned
//! candidate grid, `(line, char)` keyed remount, inline manual field above the
//! grid) with the old desktop source tint for non-head candidates.

use std::rc::Rc;

use rune::tok::Theme;
use rune::{
    col, el, row, text, text_input, El, Pixels, ScrollSpec, SurfaceFit, TextEdit, TextStyle,
    Transition, Tx, TxHandler,
};
use serde::{Deserialize, Serialize};

use crate::action::{ActionSink, OverlayAction};
use crate::lookup::PanelPlacement;
use crate::theme::{self, radius, space, typography, SheetStyle};
use crate::widgets;

/// One candidate character in the alternatives grid.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CandidateModel {
    #[serde(rename = "char")]
    pub ch: String,
    pub selected: bool,
    pub source: String,
}

/// Preview crop for an alternatives anchor. Pixels are keyed by the anchor so
/// a late crop for an earlier character is ignored.
#[derive(Clone)]
pub struct AlternativesPreview {
    pub line: usize,
    pub char: usize,
    pub pixels: Pixels,
}

/// Serde-friendly alternatives model (mobile JSON shape).
#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AlternativesModel {
    pub line: usize,
    pub char: usize,
    pub manual: bool,
    pub candidates: Vec<CandidateModel>,
    /// Host flag enabling the manual correction row.
    pub allow_manual: bool,
    /// Optional glyph fallback when no preview crop is available.
    pub fallback_glyph: Option<String>,
    /// Host-supplied crop (skipped in serde snapshots).
    #[serde(skip)]
    pub preview: Option<AlternativesPreview>,
}

impl Default for AlternativesModel {
    fn default() -> Self {
        Self {
            line: 0,
            char: 0,
            manual: false,
            candidates: Vec::new(),
            allow_manual: true,
            fallback_glyph: None,
            preview: None,
        }
    }
}

impl std::fmt::Debug for AlternativesModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlternativesModel")
            .field("line", &self.line)
            .field("char", &self.char)
            .field("manual", &self.manual)
            .field("candidates", &self.candidates)
            .field("allow_manual", &self.allow_manual)
            .field("fallback_glyph", &self.fallback_glyph)
            .field("preview", &self.preview.as_ref().map(|p| (p.line, p.char)))
            .finish()
    }
}

/// Host-bound manual text input. The host owns the `TextEdit` in its Rune
/// state (and attaches `.on_edit`), while `read_text` lets the shared Apply
/// button see the current text without depending on host state.
pub struct ManualInput {
    pub field: El,
    pub read_text: Rc<dyn Fn() -> String>,
}

impl ManualInput {
    pub fn new(field: El, read_text: impl Fn() -> String + 'static) -> Self {
        Self {
            field,
            read_text: Rc::new(read_text),
        }
    }
}

/// Compute how many 46 pt candidate cells fit in one grid row.
///
/// `panel_width` is the panel's outer width in points (same units as the
/// mobile `image_points().0` formula). A preview column reserves 96 pt + 10 pt
/// gap; the mobile form deliberately packs rows from the right.
pub fn candidates_per_row(panel_width: f32, has_preview: bool) -> usize {
    let avail = panel_width
        - theme::sheet::PADDING * 2.0
        - if has_preview {
            theme::chips::PREVIEW_WIDTH + 10.0
        } else {
            0.0
        };
    let gap = theme::chips::CANDIDATE_GAP;
    let step = theme::chips::CANDIDATE_SIZE + gap;
    (((avail + gap) / step).floor() as usize).clamp(1, 6)
}

/// The fallback glyph shown in the preview column when no crop exists.
pub fn fallback_glyph(model: &AlternativesModel) -> String {
    if let Some(glyph) = model
        .fallback_glyph
        .as_deref()
        .filter(|g| !g.trim().is_empty())
    {
        return glyph.to_string();
    }
    model
        .candidates
        .iter()
        .find(|c| c.selected)
        .or_else(|| model.candidates.first())
        .map(|c| c.ch.clone())
        .filter(|c| !c.is_empty())
        .unwrap_or_else(|| "?".to_string())
}

/// Non-head source candidates are tinted with the shared source tint.
pub fn candidate_color(source: &str, selected: bool, theme: &Theme) -> rune::Color {
    if selected {
        theme.text
    } else if !source.is_empty() && !source.eq_ignore_ascii_case("head") {
        theme::source_tint()
    } else {
        theme.text
    }
}

/// Render the alternatives sheet/panel.
pub fn alternatives_panel(
    model: &AlternativesModel,
    theme: &Theme,
    layout: &PanelPlacement,
    manual: Option<ManualInput>,
    actions: &ActionSink<OverlayAction>,
) -> El {
    let line = model.line;
    let char = model.char;

    let preview = model
        .preview
        .as_ref()
        .filter(|p| p.line == line && p.char == char)
        .map(|p| p.pixels.clone());
    let has_preview = preview.is_some();
    let glyph = fallback_glyph(model);
    let preview_box = if let Some(pixels) = preview {
        el()
            .key("alternatives-preview")
            .w(theme::chips::PREVIEW_WIDTH)
            .h_full()
            .radius(radius::PREVIEW)
            .fill(theme.bg)
            .pixels_fit(&pixels, SurfaceFit::Fit)
    } else {
        el()
            .key("alternatives-preview")
            .w(theme::chips::PREVIEW_WIDTH)
            .h_full()
            .radius(radius::PREVIEW)
            .fill(theme.bg)
            .center()
            .child(
                text(glyph)
                    .font(TextStyle::new(56.0, 500.0))
                    .color(theme.text),
            )
    };

    let mut header = row().w_full().items_center().gap(10.0);
    header = header.child(
        text("Alternatives")
            .font(typography::SHEET_TITLE)
            .color(theme.text)
            .grow(1.0),
    );
    {
        let sink = actions.clone();
        header = header.child(
            widgets::circle_button(
                "×",
                "Close",
                theme::sheet::HEADER_BUTTON,
                theme,
                move || sink.emit(OverlayAction::ClosePanel),
            )
            .key("alternatives-close"),
        );
    }

    let manual_row = if model.manual && model.allow_manual {
        let (field, read_text) = match manual {
            Some(manual) => (manual.field, manual.read_text),
            None => {
                let edit = TextEdit::new("");
                let field = text_input(&edit, typography::BODY)
                    .key("manual")
                    .single_line()
                    .label("Correct character")
                    .placeholder("Type the character", theme.text_secondary)
                    .color(theme.text);
                let field = widgets::field_chrome(field, theme);
                (field, Rc::new(|| String::new()) as Rc<dyn Fn() -> String>)
            }
        };
        let sink = actions.clone();
        let apply = el()
            .key("manual-apply")
            .role("button")
            .label("Apply")
            .size(64.0, 42.0)
            .radius(radius::FIELD)
            .fill(theme.indicator)
            .center()
            .on_press(TxHandler::any(move |_tx: &mut Tx| {
                if let Some(ch) = read_text().trim().chars().next() {
                    sink.emit(OverlayAction::Manual {
                        line,
                        char,
                        text: ch.to_string(),
                    });
                }
            }))
            .child(
                text("Set")
                    .font(typography::BODY)
                    .color(theme.text),
            );
        Some(
            row()
                .w_full()
                .gap(space::SM)
                .items_center()
                .child(field.grow(1.0))
                .child(apply),
        )
    } else {
        None
    };

    let panel_width = layout.width.unwrap_or(411.0);
    let per_row = candidates_per_row(panel_width, has_preview);
    let mut body = col().w_full().gap(space::SM);
    let mut grid_row = row().w_full().gap(theme::chips::CANDIDATE_GAP).child(el().grow(1.0));
    let mut in_row = 0usize;
    for (index, candidate) in model.candidates.iter().enumerate() {
        let ch = candidate.ch.clone();
        let source = candidate.source.clone();
        let sink = actions.clone();
        let label = ch.clone();
        let cell = el()
            .key(format!("candidate-{line}-{char}-{index}"))
            .role("button")
            .label(ch.clone())
            .size(
                theme::chips::CANDIDATE_SIZE,
                theme::chips::CANDIDATE_SIZE,
            )
            .radius(theme::chips::CANDIDATE_RADIUS)
            .fill(if candidate.selected {
                theme.indicator
            } else {
                theme.control_off
            })
            .center()
            .on_press(TxHandler::any(move |_tx: &mut Tx| {
                sink.emit(OverlayAction::Candidate {
                    line,
                    char,
                    ch: ch.clone(),
                    source: source.clone(),
                });
            }))
            .child(
                text(label)
                    .font(TextStyle::new(20.0, 500.0))
                    .color(candidate_color(&candidate.source, candidate.selected, theme)),
            );
        grid_row = grid_row.child(cell);
        in_row += 1;
        if in_row == per_row {
            body = body.child(grid_row);
            grid_row = row().w_full().gap(theme::chips::CANDIDATE_GAP).child(el().grow(1.0));
            in_row = 0;
        }
    }
    if in_row > 0 {
        body = body.child(grid_row);
    }

    let grid = col()
        .key("alternatives-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .child(body);

    let mut panel = col()
        .key(format!("alternatives-panel-{}-{}", line, char))
        .padding(theme::sheet::PADDING)
        .gap(theme::sheet::GAP)
        .fill(theme.card)
        .on_press(TxHandler::any(|_tx: &mut Tx| {}))
        .child(header);
    if let Some(row) = manual_row {
        panel = panel.child(row);
    }
    panel = panel.child(
        row()
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .gap(10.0)
            .child(preview_box)
            .child(grid),
    );

    match layout.style {
        SheetStyle::BottomSheet => {
            panel = panel
                .pin(None, layout.top_pin, None, layout.bottom_pin)
                .w_full()
                .h(layout.panel_h.max(1.0))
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

    #[test]
    fn candidates_per_row_matches_mobile_formula() {
        // 411 wide with preview: avail 411-24-96-10 = 281; (281+6)/52 = 5.5 -> 5.
        assert_eq!(candidates_per_row(411.0, true), 5);
        // 300 wide with preview: avail 170; (170+6)/52 = 3.38 -> 3.
        assert_eq!(candidates_per_row(300.0, true), 3);
        // Without preview, 6 cap.
        assert_eq!(candidates_per_row(411.0, false), 6);
        // Tiny widths clamp to 1.
        assert_eq!(candidates_per_row(50.0, true), 1);
    }

    #[test]
    fn fallback_glyph_prefers_selected_then_first() {
        let mut model = AlternativesModel::default();
        assert_eq!(fallback_glyph(&model), "?");
        model.candidates = vec![
            CandidateModel { ch: "あ".into(), selected: false, source: String::new() },
            CandidateModel { ch: "い".into(), selected: true, source: "lm".into() },
        ];
        assert_eq!(fallback_glyph(&model), "い");
        model.fallback_glyph = Some("う".into());
        assert_eq!(fallback_glyph(&model), "う");
    }

    #[test]
    fn candidates_serde_matches_mobile_json() {
        let model: AlternativesModel = serde_json::from_str(
            r#"{"line":1,"char":2,"manual":true,"candidates":[{"char":"あ","selected":true,"source":"head"},{"char":"い","selected":false,"source":"lm"}]}"#,
        )
        .unwrap();
        assert_eq!(model.line, 1);
        assert_eq!(model.char, 2);
        assert!(model.manual);
        assert_eq!(model.candidates[0].ch, "あ");
        assert!(model.candidates[0].selected);
        assert_eq!(model.candidates[1].source, "lm");
    }

    #[test]
    fn source_tint_applies_to_non_head_candidates() {
        let theme = theme::overlay_theme();
        assert_eq!(candidate_color("head", false, &theme), theme.text);
        assert_eq!(candidate_color("", false, &theme), theme.text);
        assert_eq!(candidate_color("lm", false, &theme), theme::source_tint());
        assert_eq!(candidate_color("component", false, &theme), theme::source_tint());
        assert_eq!(candidate_color("lm", true, &theme), theme.text);
    }

    struct AltState {
        model: AlternativesModel,
        theme: Theme,
        actions: ActionSink<OverlayAction>,
    }

    fn alt_view(s: &AltState, _cx: &mut rune::Cx<AltState>) -> El {
        col().w(411.0).h(600.0).child(alternatives_panel(
            &s.model,
            &s.theme,
            &PanelPlacement::sheet(300.0, false, None, Some(0.0)),
            None,
            &s.actions,
        ))
    }

    #[test]
    fn alternatives_panel_renders_and_emits_candidate() {
        let (sink, queue) = ActionSink::queue();
        let model = AlternativesModel {
            line: 1,
            char: 2,
            manual: true,
            candidates: vec![
                CandidateModel { ch: "あ".into(), selected: true, source: "head".into() },
                CandidateModel { ch: "い".into(), selected: false, source: "lm".into() },
                CandidateModel { ch: "う".into(), selected: false, source: "component".into() },
            ],
            ..Default::default()
        };
        let state = AltState {
            model,
            theme: theme::overlay_theme(),
            actions: sink,
        };
        let mut rt = rune::Runtime::new(
            state,
            alt_view,
            (411.0, 600.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("alternatives-panel-1-2").is_some());
        assert!(rt.find("alternatives-preview").is_some());
        assert!(rt.find("manual-apply").is_some());
        rt.click("candidate-1-2-1");
        assert_eq!(
            queue.take(),
            vec![OverlayAction::Candidate {
                line: 1,
                char: 2,
                ch: "い".into(),
                source: "lm".into(),
            }]
        );
    }
}
