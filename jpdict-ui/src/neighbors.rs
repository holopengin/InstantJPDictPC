//! Neighbour character strip / column.
//!
//! Mobile uses a horizontal scrolling strip pinned around the lookup sheet;
//! desktop can use the vertical column variant beside the dictionary panel
//! (with vertical presentation forms while the window is landscape).

use rune::tok::Theme;
use rune::{
    col, el, row, text, El, PointerHandler, ScrollSpec, TextStyle, Tx, TxHandler,
};
use serde::{Deserialize, Serialize};

use jpdict_core::util::japanese::to_vertical_glyph;

use crate::action::{ActionSink, OverlayAction};
use crate::theme::{self, radius, Orientation};

/// One neighbour line's chars.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct NeighborLineModel {
    pub line: usize,
    pub chars: Vec<String>,
}

/// Serde-friendly neighbour model (mobile JSON shape).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct NeighborsModel {
    pub lines: Vec<NeighborLineModel>,
    pub selected_line: usize,
    pub selected_char: usize,
}

/// Layout inputs for the neighbour surface.
#[derive(Clone, Debug)]
pub struct NeighborsLayout {
    pub orientation: Orientation,
    /// Landscape desktop chips use vertical presentation forms.
    pub is_landscape: bool,
    pub top_pin: Option<f32>,
    pub bottom_pin: Option<f32>,
    pub left_pin: Option<f32>,
    pub right_pin: Option<f32>,
    /// Viewport width used to centre the selected chip in the horizontal strip.
    pub viewport_w: f32,
    /// Column width for the vertical variant.
    pub width: f32,
    /// Viewport height used to centre the selected chip in the vertical column.
    pub viewport_h: f32,
    /// Enable the long-press copy hook on chips.
    pub long_press_copy: bool,
}

impl Default for NeighborsLayout {
    fn default() -> Self {
        Self {
            orientation: Orientation::Horizontal,
            is_landscape: false,
            top_pin: None,
            bottom_pin: None,
            left_pin: None,
            right_pin: None,
            viewport_w: 411.0,
            width: theme::sheet::NEIGHBOR_COLUMN_WIDTH,
            viewport_h: 600.0,
            long_press_copy: true,
        }
    }
}

/// Desktop chip rule: vertical presentation forms in landscape, plain text in
/// portrait.
pub fn chip_label(value: &str, vertical_forms: bool) -> String {
    if vertical_forms {
        value.chars().map(to_vertical_glyph).collect()
    } else {
        value.to_string()
    }
}

/// Scroll offset that centres an item whose left/top edge starts at `cursor`.
pub fn selected_scroll_offset(cursor: f32, chip_size: f32, viewport_extent: f32) -> f32 {
    (cursor + chip_size * 0.5 - viewport_extent * 0.5).max(0.0)
}

/// Render the neighbour strip (horizontal) or column (vertical).
pub fn neighbors_strip(
    model: &NeighborsModel,
    theme: &Theme,
    layout: &NeighborsLayout,
    actions: &ActionSink<OverlayAction>,
) -> El {
    let has_lines = model.lines.iter().any(|l| !l.chars.is_empty());
    if !has_lines {
        return el();
    }
    let chip = theme::chips::NEIGHBOR_SIZE;
    let gap = theme::chips::NEIGHBOR_GAP;
    let pad = 4.0f32;
    let vertical = layout.orientation == Orientation::Vertical;
    let vertical_forms = vertical && layout.is_landscape;
    let strip_key = if vertical {
        "neighbor-column"
    } else {
        "neighbor-strip"
    };

    let mut content = if vertical {
        col().gap(gap).items_center().padding(pad)
    } else {
        row().gap(gap).items_center().padding(pad)
    };

    let mut cursor = pad;
    let mut rendered_lines = 0usize;
    for line in model.lines.iter().filter(|line| !line.chars.is_empty()) {
        if rendered_lines > 0 {
            if vertical {
                content = content.child(el().w(24.0).h(1.0).fill(theme.separator));
            } else {
                content = content.child(
                    el()
                        .w(1.0)
                        .h(theme::chips::NEIGHBOR_SEPARATOR_HEIGHT)
                        .fill(theme.separator),
                );
            }
            cursor += 1.0 + gap;
        }
        rendered_lines += 1;
        let line_no = line.line;
        for (idx, ch) in line.chars.iter().enumerate() {
            let selected = line_no == model.selected_line && idx == model.selected_char;
            let label = chip_label(ch, vertical_forms);
            let chip_key = if selected {
                format!("neighbor-selected-{}-{}", line_no, idx)
            } else {
                format!("neighbor-{}-{}", line_no, idx)
            };
            let sink = actions.clone();
            let mut chip_el = el()
                .key(chip_key)
                .role("button")
                .label(ch.clone())
                .size(chip, chip)
                .radius(theme::chips::NEIGHBOR_RADIUS)
                .fill(if selected {
                    theme.indicator
                } else {
                    theme.control_off
                })
                .center()
                .on_press(TxHandler::any(move |_tx: &mut Tx| {
                    if selected {
                        sink.emit(OverlayAction::Alternatives {
                            line: line_no,
                            char: idx,
                        });
                    } else {
                        sink.emit(OverlayAction::Lookup {
                            line: line_no,
                            char: idx,
                        });
                    }
                }))
                .child(
                    text(label)
                        .font(TextStyle::new(16.0, 500.0))
                        .color(theme.text),
                );
            if layout.long_press_copy {
                let sink = actions.clone();
                chip_el = chip_el.on_long_press_handler(PointerHandler::any(move |_p, _tx| {
                    sink.emit(OverlayAction::LongPressCopy {
                        line: line_no,
                        char: idx,
                    });
                }));
            }
            if selected {
                if vertical {
                    let target_y =
                        selected_scroll_offset(cursor, chip, layout.viewport_h.max(1.0));
                    chip_el = chip_el.on_mount_handler(TxHandler::any(move |tx: &mut Tx| {
                        tx.scroll_to_y("neighbor-column", target_y);
                    }));
                } else {
                    let target_x =
                        selected_scroll_offset(cursor, chip, layout.viewport_w.max(1.0));
                    chip_el = chip_el.on_mount_handler(TxHandler::any(move |tx: &mut Tx| {
                        tx.scroll_to_x("neighbor-strip", target_x);
                    }));
                }
            }
            content = content.child(chip_el);
            cursor += chip + gap;
        }
    }

    if vertical {
        let mut column = col()
            .key(strip_key)
            .w(layout.width.max(1.0))
            .h(layout.viewport_h.max(1.0))
            .fill(theme.card)
            .radius(radius::CHIP_ALT)
            .scroll(ScrollSpec::default())
            .on_press(TxHandler::any(|_tx: &mut Tx| {}))
            .child(content);
        if layout.left_pin.is_some()
            || layout.top_pin.is_some()
            || layout.right_pin.is_some()
            || layout.bottom_pin.is_some()
        {
            column = column.pin(
                layout.left_pin,
                layout.top_pin,
                layout.right_pin,
                layout.bottom_pin,
            );
        }
        column
    } else {
        let strip = row()
            .key(strip_key)
            .pin(
                Some(layout.left_pin.unwrap_or(theme::chips::STRIP_INSET)),
                layout.top_pin,
                Some(layout.right_pin.unwrap_or(theme::chips::STRIP_INSET)),
                layout.bottom_pin,
            )
            .h(theme::chips::STRIP_HEIGHT)
            .fill(theme.card)
            .radius(theme::chips::STRIP_RADIUS)
            .scroll_x()
            .on_press(TxHandler::any(|_tx: &mut Tx| {}))
            .child(content);
        strip
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::Orientation;

    fn sample() -> NeighborsModel {
        NeighborsModel {
            lines: vec![
                NeighborLineModel { line: 0, chars: vec!["あ".into(), "い".into()] },
                NeighborLineModel { line: 1, chars: vec!["う".into()] },
            ],
            selected_line: 1,
            selected_char: 0,
        }
    }

    #[test]
    fn chip_label_maps_vertical_forms_only_when_requested() {
        assert_eq!(chip_label("あ", false), "あ");
        // Long vowel / brackets have vertical presentation forms.
        let v = chip_label("ー", true);
        assert_ne!(v, "ー");
        assert_eq!(chip_label("あ", true), "あ");
    }

    #[test]
    fn selected_offset_centres_and_clamps_at_zero() {
        assert_eq!(selected_scroll_offset(0.0, 34.0, 300.0), 0.0);
        assert_eq!(selected_scroll_offset(100.0, 34.0, 300.0), 0.0);
        assert!((selected_scroll_offset(200.0, 34.0, 300.0) - 67.0).abs() < 1e-5);
    }

    #[test]
    fn neighbors_json_matches_mobile_shape() {
        let model: NeighborsModel = serde_json::from_str(
            r#"{"lines":[{"line":0,"chars":["あ","い"]}],"selectedLine":0,"selectedChar":1}"#,
        )
        .unwrap();
        assert_eq!(model.selected_line, 0);
        assert_eq!(model.selected_char, 1);
        assert_eq!(model.lines[0].chars[1], "い");
    }

    struct NeighborState {
        model: NeighborsModel,
        theme: Theme,
        layout: NeighborsLayout,
        actions: ActionSink<OverlayAction>,
    }

    fn horizontal_view(s: &NeighborState, _cx: &mut rune::Cx<NeighborState>) -> El {
        col()
            .w(411.0)
            .h(600.0)
            .child(neighbors_strip(&s.model, &s.theme, &s.layout, &s.actions))
    }

    #[test]
    fn horizontal_strip_renders_and_actions_route() {
        let (sink, queue) = ActionSink::queue();
        let state = NeighborState {
            model: sample(),
            theme: theme::overlay_theme(),
            layout: NeighborsLayout::default(),
            actions: sink,
        };
        let mut rt = rune::Runtime::new(
            state,
            horizontal_view,
            (411.0, 600.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("neighbor-strip").is_some());
        assert!(rt.find("neighbor-selected-1-0").is_some());
        // Selecting an unselected chip queues lookup; tapping selected opens alternatives.
        rt.click("neighbor-0-0");
        rt.click("neighbor-selected-1-0");
        assert_eq!(
            queue.take(),
            vec![
                OverlayAction::Lookup { line: 0, char: 0 },
                OverlayAction::Alternatives { line: 1, char: 0 },
            ]
        );
    }

    #[test]
    fn vertical_column_variant_renders() {
        struct VertState {
            model: NeighborsModel,
            theme: Theme,
            layout: NeighborsLayout,
            actions: ActionSink<OverlayAction>,
        }
        fn view(s: &VertState, _cx: &mut rune::Cx<VertState>) -> El {
            col()
                .w(42.0)
                .h(600.0)
                .child(neighbors_strip(&s.model, &s.theme, &s.layout, &s.actions))
        }
        let (sink, _q) = ActionSink::queue();
        let state = VertState {
            model: sample(),
            theme: theme::overlay_theme(),
            layout: NeighborsLayout {
                orientation: Orientation::Vertical,
                is_landscape: true,
                width: 42.0,
                viewport_h: 600.0,
                ..Default::default()
            },
            actions: sink,
        };
        let mut rt = rune::Runtime::new(
            state,
            view,
            (42.0, 600.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("neighbor-column").is_some());
        assert!(rt.find("neighbor-selected-1-0").is_some());
    }
}
