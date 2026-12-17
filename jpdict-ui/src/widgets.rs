//! Shared Rune widget primitives styled exclusively from [`crate::theme`] tokens.
//!
//! Every primitive returns a plain [`rune::El`] and reports interaction through a
//! closure, so hosts can adapt it to their own action queues without the shared
//! crate depending on host state or platform I/O.

use rune::tok::Theme;
use rune::{
    col, el, row, text, Color, Drag, El, Phase, ScrollSpec, TextStyle, Tx, TxHandler,
};

use crate::theme::{self, radius, space, typography};

/// A transparent fill colour.
pub fn transparent() -> Color {
    Color::TRANSPARENT
}

/// Styled title text.
pub fn title_text(value: impl Into<String>, theme: &Theme) -> El {
    text(value.into())
        .font(typography::TITLE)
        .color(theme.text)
        .wrap()
}

/// Styled body text.
pub fn body_text(value: impl Into<String>, theme: &Theme) -> El {
    text(value.into())
        .font(typography::BODY)
        .color(theme.text)
        .wrap()
}

/// Secondary/caption text.
pub fn secondary_text(value: impl Into<String>, theme: &Theme) -> El {
    text(value.into())
        .font(typography::SECTION)
        .color(theme.text_secondary)
        .wrap()
}

/// Circular icon button used by sheet headers, back handles and modal close.
pub fn circle_button(
    icon: &str,
    label: &str,
    size: f32,
    theme: &Theme,
    on_press: impl Fn() + 'static,
) -> El {
    let icon = icon.to_string();
    let emit = std::rc::Rc::new(on_press);
    el()
        .role("button")
        .label(label.to_string())
        .size(size, size)
        .radius(size * 0.5)
        .fill(theme.control_off)
        .center()
        .on_press(TxHandler::any(move |_tx: &mut Tx| emit()))
        .child(
            text(icon)
                .font(TextStyle::new((size * 0.45).max(12.0), 500.0))
                .color(theme.text),
        )
}

/// Small neutral tag chip (mobile `tag_chip`).
pub fn tag_chip(tag: &str, theme: &Theme) -> El {
    text(tag.to_string())
        .font(typography::SECTION)
        .color(theme.text)
        .padding(4.0)
        .fill(theme.control_off)
        .radius(radius::TAG)
}

/// Tag chip with an explicit semantic background (entry POS tags).
pub fn colored_tag_chip(tag: &str, background: Color, foreground: Color) -> El {
    el()
        .px(4.0)
        .py(1.0)
        .radius(radius::TAG)
        .fill(background)
        .child(
            text(tag.to_string())
                .font(typography::ENTRY_TAG)
                .color(foreground),
        )
}

/// Panel/sheet header row: optional leading control, grow title, optional
/// loading caption and trailing controls.
pub fn panel_header(
    theme: &Theme,
    leading: Option<El>,
    title: &str,
    caption: Option<&str>,
    trailing: Vec<El>,
) -> El {
    let mut header = row().w_full().items_center().gap(space::SM);
    if let Some(leading) = leading {
        header = header.child(leading);
    }
    header = header.child(
        text(title.to_string())
            .font(typography::SHEET_TITLE)
            .color(theme.text)
            .grow(1.0)
            .wrap(),
    );
    if let Some(caption) = caption {
        header = header.child(
            text(caption.to_string())
                .font(typography::SECTION)
                .color(theme.text_secondary),
        );
    }
    for child in trailing {
        header = header.child(child);
    }
    header
}

/// Mobile switch: 38×22 track with an 18 pt knob.
pub fn switch(checked: bool, theme: &Theme) -> El {
    let track = if checked {
        theme.indicator
    } else {
        theme.control_off
    };
    let knob_x = if checked { 20.0 } else { 2.0 };
    el()
        .w(theme::control::SWITCH_WIDTH)
        .h(theme::control::SWITCH_HEIGHT)
        .radius(theme::control::SWITCH_HEIGHT * 0.5)
        .fill(track)
        .child(
            el()
                .absolute(knob_x, 2.0)
                .size(theme::control::SWITCH_KNOB, theme::control::SWITCH_KNOB)
                .radius(theme::control::SWITCH_KNOB * 0.5)
                .fill(theme.knob),
        )
}

/// Radio indicator: 20 pt ring with a 10 pt dot when selected.
pub fn radio(selected: bool, theme: &Theme) -> El {
    el()
        .size(theme::control::RADIO_SIZE, theme::control::RADIO_SIZE)
        .radius(theme::control::RADIO_SIZE * 0.5)
        .border(
            2.0,
            if selected {
                theme.indicator
            } else {
                theme.control_off
            },
        )
        .center()
        .child(
            el()
                .size(10.0, 10.0)
                .radius(5.0)
                .fill(if selected {
                    theme.indicator
                } else {
                    Color::TRANSPARENT
                }),
        )
}

/// Pure slider drag math: pointer `x` within `width`, clamped to `[min, max]`
/// and snapped to `step` when positive.
pub fn slider_value_at(x: f32, width: f32, min: f32, max: f32, step: f32) -> f32 {
    let f = (x / width.max(1.0)).clamp(0.0, 1.0);
    let mut value = min + (max - min) * f;
    if step > 0.0 {
        value = min + ((value - min) / step).round() * step;
    }
    value.clamp(min, max)
}

/// Fraction of the slider track filled for `value`.
pub fn slider_fraction(value: f32, min: f32, max: f32) -> f32 {
    if max > min {
        ((value - min) / (max - min)).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Slider row card used by the generic app-UI tree.
pub fn slider(
    title: &str,
    subtitle: &str,
    value: f32,
    min: f32,
    max: f32,
    step: f32,
    theme: &Theme,
    accent: Color,
    on_change: impl Fn(f32) + 'static,
) -> El {
    let value = value.clamp(min, max);
    let frac = slider_fraction(value, min, max);
    let emit = std::rc::Rc::new(on_change);
    let mut e = col().w_full().gap(space::XS).padding(space::XS);
    e = e.child(
        text(title.to_string())
            .font(typography::SECTION)
            .color(theme.text)
            .w_full()
            .wrap(),
    );
    if !subtitle.is_empty() {
        e = e.child(
            text(subtitle.to_string())
                .font(typography::SECTION)
                .color(accent)
                .w_full()
                .wrap(),
        );
    }
    e.child(
        el()
            .w_full()
            .h(32.0)
            .on_drag_any(move |d: &mut Drag, _tx: &mut Tx| {
                if d.phase == Phase::Up {
                    emit(slider_value_at(d.x, d.w, min, max, step));
                }
            })
            .child(
                el()
                    .w_full()
                    .h(theme::control::PROGRESS_HEIGHT)
                    .radius(theme::control::PROGRESS_HEIGHT * 0.5)
                    .fill(theme.control_off)
                    .child(
                        el()
                            .w_frac(frac.max(0.02))
                            .h(theme::control::PROGRESS_HEIGHT)
                            .radius(theme::control::PROGRESS_HEIGHT * 0.5)
                            .fill(accent),
                    ),
            ),
    )
}

/// Chip (selected uses accent + knob text).
pub fn chip(label: &str, selected: bool, theme: &Theme, accent: Color) -> El {
    text(label.to_string())
        .font(typography::SECTION)
        .color(if selected { theme.knob } else { theme.text })
        .padding(6.0)
        .radius(radius::CHIP)
        .fill(if selected {
            accent
        } else {
            theme.control_off
        })
}

/// Progress bar: optional label above a 6 pt track filled to `progress` (0..1).
pub fn progress_bar(label: Option<&str>, progress: f32, theme: &Theme, accent: Color) -> El {
    let p = progress.clamp(0.0, 1.0);
    let mut bar = col().w_full().gap(space::XS);
    if let Some(label) = label {
        if !label.is_empty() {
            bar = bar.child(
                text(label.to_string())
                    .font(typography::SECTION)
                    .color(theme.text_secondary)
                    .wrap(),
            );
        }
    }
    bar.child(
        el()
            .w_full()
            .h(theme::control::PROGRESS_HEIGHT)
            .radius(theme::control::PROGRESS_HEIGHT * 0.5)
            .fill(theme.control_off)
            .child(
                el()
                    .w_frac(p.max(0.02))
                    .h(theme::control::PROGRESS_HEIGHT)
                    .radius(theme::control::PROGRESS_HEIGHT * 0.5)
                    .fill(accent),
            ),
    )
}

/// Generic row with title/subtitle, optional trailing element/text and chevron.
#[allow(clippy::too_many_arguments)]
pub fn list_row(
    key: &str,
    title: &str,
    subtitle: &str,
    trailing: Option<El>,
    trailing_text: &str,
    chevron: bool,
    disabled: bool,
    theme: &Theme,
    accent: Color,
    on_press: impl Fn() + 'static,
) -> El {
    let emit = std::rc::Rc::new(on_press);
    let mut e = el()
        .key(key.to_string())
        .role("button")
        .label(title.to_string())
        .w_full()
        .min_h(theme::control::ROW_MIN_HEIGHT)
        .items_center()
        .gap(10.0)
        .padding(10.0)
        .fill(Color::TRANSPARENT);
    if !disabled {
        e = e.on_press(TxHandler::any(move |_tx: &mut Tx| emit()));
    } else {
        e = e.opacity(0.45);
    }
    let mut labels = col().grow(1.0).gap(2.0).child(
        text(title.to_string())
            .font(typography::BODY)
            .color(theme.text)
            .wrap(),
    );
    if !subtitle.is_empty() {
        labels = labels.child(
            text(subtitle.to_string())
                .font(typography::SECTION)
                .color(theme.text_secondary)
                .wrap(),
        );
    }
    e = e.child(labels);
    if let Some(trailing) = trailing {
        e = e.child(trailing);
    }
    if !trailing_text.is_empty() {
        e = e.child(
            text(trailing_text.to_string())
                .font(typography::SECTION)
                .color(accent),
        );
    }
    if chevron {
        e = e.child(
            text("›".to_string())
                .font(TextStyle::new(22.0, 500.0))
                .color(theme.text_secondary),
        );
    }
    e
}

/// Card / section container with mobile radius, padding, border and title.
pub fn card_section(title: Option<&str>, theme: &Theme, children: Vec<El>) -> El {
    let mut card = col()
        .w_full()
        .gap(10.0)
        .padding(space::LG)
        .fill(theme.card)
        .radius(radius::CARD)
        .border(1.0, theme.card_border);
    if let Some(title) = title {
        if !title.is_empty() {
            card = card.child(
                text(title.to_string())
                    .font(typography::CARD_TITLE)
                    .color(theme.text)
                    .w_full()
                    .wrap(),
            );
        }
    }
    card.children(children)
}

/// Horizontal separator.
pub fn divider(theme: &Theme) -> El {
    el().w_full().h(1.0).fill(theme.separator)
}

/// Vertical spacer of `height` logical points.
pub fn spacer(height: f32) -> El {
    el().h(height)
}

/// Push a styled text input into the shared field chrome (46 pt, radius 10).
/// Hosts build the `text_input` (and bind its `on_edit` handler to their own
/// state) and pass the element here.
pub fn field_chrome(field: El, theme: &Theme) -> El {
    field
        .min_h(theme::control::FIELD_HEIGHT)
        .padding(space::MD)
        .radius(radius::FIELD)
        .fill(theme.control_off)
}

/// Full-screen modal scrim centred on its child card.
pub fn modal_scrim(child: El) -> El {
    el()
        .pin(Some(0.0), Some(0.0), Some(0.0), Some(0.0))
        .fill(theme::modal_scrim())
        .center()
        .child(child)
}

/// In-overlay toast chip.
pub fn toast(message: &str, theme: &Theme) -> El {
    text(message.to_string())
        .font(typography::BODY)
        .color(theme.text)
        .padding(10.0)
        .fill(theme.card)
        .radius(radius::TOAST)
        .wrap()
}

/// Disclosure header + optional children.
pub fn disclosure(
    key: &str,
    title: &str,
    open: bool,
    _theme: &Theme,
    accent: Color,
    on_toggle: impl Fn() + 'static,
    children: Vec<El>,
) -> El {
    let emit = std::rc::Rc::new(on_toggle);
    let mut e = el()
        .key(key.to_string())
        .w_full()
        .role("button")
        .label(title.to_string())
        .padding(space::XS)
        .on_press(TxHandler::any(move |_tx: &mut Tx| emit()))
        .child(
            text(title.to_string())
                .font(typography::SECTION)
                .color(accent),
        );
    if open {
        e = e.child(col().w_full().gap(space::XS).children(children));
    }
    e
}

/// FAB content (host positions it with `.pin(...)`).
pub fn fab_button(
    key: &str,
    label: &str,
    theme: &Theme,
    accent: Color,
    on_press: impl Fn() + 'static,
) -> El {
    let emit = std::rc::Rc::new(on_press);
    el()
        .key(key.to_string())
        .role("button")
        .label(label.to_string())
        .h(theme::control::FAB_HEIGHT)
        .padding(space::XL)
        .radius(radius::FAB)
        .fill(accent)
        .center()
        .on_press(TxHandler::any(move |_tx: &mut Tx| emit()))
        .child(
            text(label.to_string())
                .font(typography::BUTTON_STRONG)
                .color(theme.knob),
        )
}

/// A scrollable column helper used by sheets/panels.
pub fn scroll_column(key: Option<&str>, gap: f32, children: Vec<El>) -> El {
    let mut c = col()
        .w_full()
        .gap(gap)
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec::default());
    if let Some(key) = key {
        c = c.key(key.to_string());
    }
    c.children(children)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::{ActionSink, OverlayAction};

    #[test]
    fn slider_math_clamps_and_snaps() {
        assert_eq!(slider_value_at(0.0, 100.0, 0.0, 10.0, 0.0), 0.0);
        assert_eq!(slider_value_at(50.0, 100.0, 0.0, 10.0, 0.0), 5.0);
        assert_eq!(slider_value_at(57.0, 100.0, 0.0, 10.0, 1.0), 6.0);
        assert_eq!(slider_value_at(150.0, 100.0, 0.0, 10.0, 0.0), 10.0);
        assert_eq!(slider_value_at(-10.0, 100.0, 2.0, 8.0, 0.5), 2.0);
        assert_eq!(slider_fraction(5.0, 0.0, 10.0), 0.5);
        assert_eq!(slider_fraction(5.0, 5.0, 5.0), 0.0);
    }

    struct WidgetTestState {
        theme: Theme,
        accent: rune::Color,
        sink: ActionSink<OverlayAction>,
    }

    fn widgets_test_view(s: &WidgetTestState, _cx: &mut rune::Cx<WidgetTestState>) -> El {
        let theme = &s.theme;
        let accent = s.accent;
        col()
            .children(vec![
                circle_button("候", "Alternatives", 32.0, theme, {
                    let sink = s.sink.clone();
                    move || sink.emit(OverlayAction::ClosePanel)
                })
                .key("circle"),
                tag_chip("v1", theme),
                switch(true, theme),
                radio(false, theme),
                slider("Delay", "0.2s", 0.5, 0.0, 1.0, 0.1, theme, accent, |_| {}),
                chip("c", true, theme, accent).key("chip"),
                progress_bar(Some("Loading"), 0.4, theme, accent),
                list_row(
                    "row-1",
                    "Row",
                    "Sub",
                    None,
                    "tail",
                    true,
                    false,
                    theme,
                    accent,
                    || {},
                ),
                card_section(Some("Card"), theme, vec![body_text("body", theme)]),
                divider(theme),
                spacer(8.0),
                toast("Copied", theme),
                fab_button("fab", "Action", theme, accent, || {}),
            ])
            .w_full()
            .h_full()
            .fill(theme.bg)
    }

    #[test]
    fn widgets_render_headlessly() {
        let (sink, queue) = ActionSink::queue();
        let mut rt = rune::Runtime::new(
            WidgetTestState {
                theme: theme::app_theme(true),
                accent: theme::app_accent(0, true),
                sink,
            },
            widgets_test_view,
            (320.0, 640.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("circle").is_some());
        assert!(rt.find("row-1").is_some());
        assert!(rt.find("fab").is_some());
        assert!(queue.is_empty());
    }
}
