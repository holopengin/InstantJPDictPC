//! Generic host-driven node-tree renderer for the ordinary app UI.
//!
//! Ported from mobile's `rune_overlay/src/app_ui.rs` and restyled with the
//! shared theme tokens/widgets. Hosts build an [`AppUiModel`] natively (PC) or
//! deserialize the existing mobile camelCase JSON directly; actions flow back
//! through [`ActionSink<AppAction>`].

use rune::tok::Theme;
use rune::{
    col, el, row, text, text_input, Color, El, ScrollSpec, TextEdit, TextStyle, Tx, TxHandler,
};
use serde::{Deserialize, Serialize};

use crate::action::{ActionSink, AppAction};
use crate::theme::{self, radius, typography};
use crate::widgets;

/// Generic node in the app UI tree (same fields as mobile `RuneAppNode`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AppNode {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub title: String,
    pub subtitle: String,
    pub value: String,
    pub checked: bool,
    pub disabled: bool,
    pub selected: bool,
    pub trailing: String,
    pub style: String,
    pub progress: f32,
    pub compact: bool,
    pub min: f32,
    pub max: f32,
    pub step: f32,
    pub children: Vec<AppNode>,
}

impl AppNode {
    /// Start a node with an id and kind (`section`, `card`, `text`, `button`,
    /// `row`, `switch`, `radio`, `slider`, `chip`, `progress`, `spacer`,
    /// `divider`, `disclosure`).
    pub fn new(id: impl Into<String>, kind: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind: kind.into(),
            ..Default::default()
        }
    }

    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    pub fn with_subtitle(mut self, subtitle: impl Into<String>) -> Self {
        self.subtitle = subtitle.into();
        self
    }

    pub fn with_value(mut self, value: impl Into<String>) -> Self {
        self.value = value.into();
        self
    }

    pub fn with_trailing(mut self, trailing: impl Into<String>) -> Self {
        self.trailing = trailing.into();
        self
    }

    pub fn with_children(mut self, children: Vec<AppNode>) -> Self {
        self.children = children;
        self
    }
}

/// Manual-lookup screen payload.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ManualUi {
    pub query: String,
    pub hint: String,
    pub en_to_jp: bool,
    pub loading: bool,
}

/// Serde-friendly app UI model (mobile `AppUiState` JSON shape).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AppUiModel {
    pub screen: String,
    pub title: String,
    pub subtitle: String,
    pub status: String,
    pub toast: Option<String>,
    pub dark: bool,
    pub fab: Option<AppNode>,
    pub nodes: Vec<AppNode>,
    pub modal: Option<AppNode>,
    pub manual: Option<ManualUi>,
}

/// Host layout insets for the app view.
#[derive(Clone, Debug, Default)]
pub struct AppUiEnv {
    /// `[top, right, bottom, left]` in points.
    pub safe_area: [f32; 4],
    pub keyboard_inset: f32,
}

/// Styled display-only manual query field (no host state binding).
pub fn manual_query_field(hint: &str, theme: &Theme) -> El {
    let edit = TextEdit::new("");
    let field = text_input(&edit, typography::BODY)
        .single_line()
        .placeholder(hint.to_string(), theme.text_secondary)
        .color(theme.text);
    widgets::field_chrome(field, theme)
}

/// Style a host-owned manual query field. The host attaches `.on_edit(...)`
/// and `.on_input_change(...)` bound to its own `TextEdit` before handing the
/// element to [`app_view`].
pub fn manual_query_field_for(edit: &TextEdit, hint: &str, theme: &Theme) -> El {
    let field = text_input(edit, typography::BODY)
        .single_line()
        .placeholder(hint.to_string(), theme.text_secondary)
        .color(theme.text);
    widgets::field_chrome(field, theme)
}

/// Render the generic app screen. When `model.manual` is present the
/// manual-lookup layout is used; `manual_field` may carry a host-bound query
/// field (otherwise a display-only field is shown).
pub fn app_view(
    model: &AppUiModel,
    env: &AppUiEnv,
    manual_field: Option<El>,
    actions: &ActionSink<AppAction>,
) -> El {
    let theme = theme::app_theme(model.dark);
    let accent = theme::app_accent(0, model.dark);
    if model.manual.is_some() {
        return manual_view(model, env, &theme, accent, manual_field, actions);
    }
    let safe = env.safe_area;
    let top = safe[0].max(0.0);
    let bottom = safe[2].max(0.0);

    let mut content = col().w_full().gap(12.0);
    content = content.child(
        text(model.title.clone())
            .font(typography::APP_TITLE)
            .color(theme.text)
            .w_full()
            .wrap(),
    );
    if !model.subtitle.is_empty() {
        content = content.child(
            text(model.subtitle.clone())
                .font(typography::BODY)
                .color(theme.text_secondary)
                .w_full()
                .wrap(),
        );
    }
    if !model.status.is_empty() {
        content = content.child(
            text(model.status.clone())
                .font(typography::SECTION)
                .color(theme.text)
                .padding(10.0)
                .radius(radius::FIELD)
                .fill(theme.control_off)
                .w_full()
                .wrap(),
        );
    }
    content = content.child(
        col()
            .key("app-scroll")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .gap(10.0)
            .scroll(ScrollSpec::default())
            .children(
                model
                    .nodes
                    .iter()
                    .map(|n| node_view(n, &theme, accent, actions)),
            ),
    );

    let fab_pad = if model.fab.is_some() { 78.0 } else { 10.0 };
    let mut root = el()
        .key("app-root")
        .w_full()
        .h_full()
        .fill(theme.bg)
        .pl(14.0 + safe[3].max(0.0))
        .pr(14.0 + safe[1].max(0.0))
        .pt(top + 10.0)
        .pb(bottom + fab_pad)
        .child(content);

    if let Some(fab) = &model.fab {
        let sink = actions.clone();
        let id = fab.id.clone();
        root = root.child(
            widgets::fab_button(&fab.id, &fab.title, &theme, accent, move || {
                sink.emit(AppAction::Click { id: id.clone() })
            })
            .pin(None, None, Some(16.0 + safe[1].max(0.0)), Some(16.0 + bottom)),
        );
    }

    if let Some(toast) = &model.toast {
        root = root.child(
            row()
                .key("app-toast")
                .pin(None, Some(top + 8.0), None, None)
                .w_full()
                .justify_center()
                .child(widgets::toast(toast, &theme)),
        );
    }

    if let Some(modal) = &model.modal {
        root = root.child(modal_view(modal, &theme, accent, actions));
    }
    root
}

fn node_view(
    n: &AppNode,
    theme: &Theme,
    accent: Color,
    actions: &ActionSink<AppAction>,
) -> El {
    match n.kind.as_str() {
        "section" | "card" => {
            let title = if n.kind == "section" && !n.title.is_empty() {
                Some(n.title.as_str())
            } else {
                None
            };
            let children = n
                .children
                .iter()
                .map(|c| node_view(c, theme, accent, actions))
                .collect();
            let mut card = widgets::card_section(title, theme, children);
            if !n.id.is_empty() {
                card = card.key(n.id.clone());
            }
            card
        }
        "text" => {
            let value = if n.value.is_empty() {
                n.title.clone()
            } else {
                n.value.clone()
            };
            let mut e = text(value)
                .font(typography::component_font(&n.style))
                .color(if n.style == "error" {
                    theme::error_color()
                } else {
                    theme.text_secondary
                })
                .w_full()
                .wrap();
            if !n.id.is_empty() {
                e = e.key(n.id.clone());
            }
            e
        }
        "button" => {
            let primary = n.style == "filled" || n.style == "tonal";
            let outlined = n.style == "outlined";
            let fill = match n.style.as_str() {
                "filled" => accent,
                "tonal" => theme.control_off,
                "outlined" | "text" => Color::TRANSPARENT,
                _ => theme.control_off,
            };
            let label_color = if primary && n.style == "filled" {
                theme.knob
            } else if outlined {
                accent
            } else {
                theme.text
            };
            let mut e = el()
                .role("button")
                .label(n.title.clone())
                .key(n.id.clone())
                .w_full()
                .min_h(theme::control::BUTTON_MIN_HEIGHT)
                .center()
                .padding(12.0)
                .radius(radius::BUTTON)
                .fill(fill);
            if outlined {
                e = e.border(1.0, accent);
            }
            if !n.disabled {
                let sink = actions.clone();
                let id = n.id.clone();
                e = e.on_press(TxHandler::any(move |_tx: &mut Tx| {
                    sink.emit(AppAction::Click { id: id.clone() })
                }));
            } else {
                e = e.opacity(0.45);
            }
            e.child(
                text(if n.value.is_empty() {
                    n.title.clone()
                } else {
                    n.value.clone()
                })
                .font(typography::BUTTON)
                .color(label_color)
                .wrap(),
            )
        }
        "row" | "switch" | "radio" => {
            let is_switch = n.kind == "switch";
            let is_radio = n.kind == "radio";
            let mut e = el()
                .role(if is_switch || is_radio { "radio" } else { "button" })
                .label(n.title.clone())
                .key(n.id.clone())
                .w_full()
                .min_h(theme::control::ROW_MIN_HEIGHT)
                .items_center()
                .gap(10.0)
                .padding(10.0)
                .fill(Color::TRANSPARENT);
            if !n.disabled {
                let sink = actions.clone();
                let id = n.id.clone();
                e = e.on_press(TxHandler::any(move |_tx: &mut Tx| {
                    sink.emit(AppAction::Click { id: id.clone() })
                }));
            } else {
                e = e.opacity(0.45);
            }
            let mut labels = col().grow(1.0).gap(2.0).child(
                text(n.title.clone())
                    .font(typography::BODY)
                    .color(theme.text)
                    .wrap(),
            );
            if !n.subtitle.is_empty() {
                labels = labels.child(
                    text(n.subtitle.clone())
                        .font(typography::SECTION)
                        .color(theme.text_secondary)
                        .wrap(),
                );
            }
            e = e.child(labels);
            if is_switch {
                e = e.child(widgets::switch(n.checked, theme));
            } else if is_radio {
                e = e.child(widgets::radio(n.selected, theme));
            } else if n.trailing == "chevron" {
                e = e.child(
                    text("›")
                        .font(TextStyle::new(22.0, 500.0))
                        .color(theme.text_secondary),
                );
            } else if !n.trailing.is_empty() {
                e = e.child(
                    text(n.trailing.clone())
                        .font(typography::SECTION)
                        .color(accent),
                );
            }
            e
        }
        "slider" => {
            let value = n.value.parse::<f32>().unwrap_or(n.min).clamp(n.min, n.max);
            let sink = actions.clone();
            let id = n.id.clone();
            let mut e = widgets::slider(
                &n.title,
                &n.subtitle,
                value,
                n.min,
                n.max,
                n.step,
                theme,
                accent,
                move |v| {
                    sink.emit(AppAction::ClickValue {
                        id: id.clone(),
                        value: v,
                    })
                },
            );
            if !n.id.is_empty() {
                e = e.key(n.id.clone());
            }
            e
        }
        "chip" => {
            let mut e = widgets::chip(&n.value, n.selected, theme, accent);
            if !n.id.is_empty() {
                e = e.key(n.id.clone());
            }
            e
        }
        "progress" => {
            let title = if n.title.is_empty() {
                None
            } else {
                Some(n.title.as_str())
            };
            let mut e = widgets::progress_bar(title, n.progress, theme, accent);
            if !n.id.is_empty() {
                e = e.key(n.id.clone());
            }
            e
        }
        "spacer" => widgets::spacer(
            n.value
                .parse::<f32>()
                .ok()
                .filter(|v| *v > 0.0)
                .unwrap_or(8.0),
        ),
        "divider" => widgets::divider(theme),
        "disclosure" => {
            let children = n
                .children
                .iter()
                .map(|c| node_view(c, theme, accent, actions))
                .collect();
            let sink = actions.clone();
            let id = n.id.clone();
            widgets::disclosure(
                &n.id,
                &n.title,
                n.checked,
                theme,
                accent,
                move || sink.emit(AppAction::Click { id: id.clone() }),
                children,
            )
        }
        _ => el(),
    }
}

fn modal_view(
    n: &AppNode,
    theme: &Theme,
    accent: Color,
    actions: &ActionSink<AppAction>,
) -> El {
    let close_sink = actions.clone();
    let close_id = n.id.clone();
    let mut body = col()
        .padding(16.0)
        .gap(10.0)
        .radius(radius::MODAL)
        .fill(theme.card)
        .border(1.0, theme.card_border)
        .role("dialog")
        .label(n.title.clone())
        .modal_handler(
            true,
            TxHandler::any(move |_tx: &mut Tx| {
                close_sink.emit(AppAction::Click {
                    id: close_id.clone(),
                })
            }),
        );
    body = body.child(
        row()
            .w_full()
            .items_center()
            .gap(8.0)
            .child(
                text(n.title.clone())
                    .font(typography::MODAL_TITLE)
                    .color(theme.text)
                    .grow(1.0)
                    .wrap(),
            )
            .child({
                let sink = actions.clone();
                let id = n.id.clone();
                widgets::circle_button("×", "Close", 34.0, theme, move || {
                    sink.emit(AppAction::Click { id: id.clone() })
                })
                .key(format!("modal-close-{}", n.id))
            }),
    );
    let children: Vec<El> = n
        .children
        .iter()
        .map(|c| node_view(c, theme, accent, actions))
        .collect();
    let body = if n.compact {
        body.children(children).w(theme::control::MODAL_WIDTH).max_w(theme::control::MODAL_WIDTH)
    } else {
        body.child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .children(children),
        )
        .size(theme::control::MODAL_WIDTH, theme::control::MODAL_HEIGHT)
        .max_w(theme::control::MODAL_WIDTH)
    };
    widgets::modal_scrim(body).key(format!("modal-{}", n.id))
}

fn manual_view(
    model: &AppUiModel,
    env: &AppUiEnv,
    theme: &Theme,
    accent: Color,
    manual_field: Option<El>,
    actions: &ActionSink<AppAction>,
) -> El {
    let Some(manual) = &model.manual else {
        return col();
    };
    let safe = env.safe_area;
    let top = safe[0].max(0.0);
    let bottom = safe[2].max(env.keyboard_inset.max(0.0));

    let mut root = col()
        .key("manual-root")
        .w_full()
        .h_full()
        .fill(theme.bg)
        .pl(14.0 + safe[3].max(0.0))
        .pr(14.0 + safe[1].max(0.0))
        .pt(top + 8.0)
        .pb(bottom + 10.0)
        .gap(10.0);

    // Back button + title.
    root = root.child(
        row()
            .w_full()
            .items_center()
            .gap(10.0)
            .child(
                widgets::circle_button("←", "Back", 36.0, theme, {
                    let sink = actions.clone();
                    move || {
                        sink.emit(AppAction::Click {
                            id: "manual:back".to_string(),
                        })
                    }
                })
                .key("manual-back"),
            )
            .child(
                text("Manual lookup")
                    .font(TextStyle::new(22.0, 700.0))
                    .color(theme.text)
                    .grow(1.0)
                    .wrap(),
            ),
    );

    // Query field + Go.
    let field = manual_field.unwrap_or_else(|| manual_query_field(&manual.hint, theme));
    let go_id = "manual:submit".to_string();
    root = root.child(
        row()
            .w_full()
            .items_center()
            .gap(8.0)
            .child(field.key("manual-query").grow(1.0))
            .child(
                el()
                    .key("manual-submit")
                    .role("button")
                    .label("Go")
                    .size(58.0, theme::control::FIELD_HEIGHT)
                    .radius(radius::BUTTON)
                    .fill(accent)
                    .center()
                    .on_press(TxHandler::any({
                        let sink = actions.clone();
                        move |_tx: &mut Tx| {
                            sink.emit(AppAction::Click { id: go_id.clone() })
                        }
                    }))
                    .child(
                        text("Go")
                            .font(typography::BUTTON_STRONG)
                            .color(theme.knob),
                    ),
            ),
    );

    let mode_button = |label: &str, id: &str, selected: bool| -> El {
        let sink = actions.clone();
        let id = id.to_string();
        el()
            .key(id.replace(':', "-"))
            .role("radio")
            .label(label.to_string())
            .grow(1.0)
            .h(40.0)
            .radius(radius::FIELD)
            .center()
            .fill(if selected {
                accent
            } else {
                theme.control_off
            })
            .on_press(TxHandler::any(move |_tx: &mut Tx| {
                sink.emit(AppAction::Click { id: id.clone() })
            }))
            .child(
                text(label.to_string())
                    .font(TextStyle::new(13.0, 600.0))
                    .color(if selected { theme.knob } else { theme.text }),
            )
    };
    root = root.child(
        row()
            .w_full()
            .gap(8.0)
            .child(mode_button("JP → EN", "manual:mode:jp", !manual.en_to_jp))
            .child(mode_button("EN → JP", "manual:mode:en", manual.en_to_jp)),
    );

    if !model.status.is_empty() {
        root = root.child(
            text(model.status.clone())
                .font(typography::SECTION)
                .color(theme.text)
                .padding(10.0)
                .radius(radius::FIELD)
                .fill(theme.control_off)
                .w_full()
                .wrap(),
        );
    }
    if manual.loading {
        root = root.child(widgets::progress_bar(None, 0.5, theme, accent));
    }

    root = root.child(
        col()
            .key("manual-results")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .gap(10.0)
            .scroll(ScrollSpec::default())
            .children(
                model
                    .nodes
                    .iter()
                    .map(|n| node_view(n, theme, accent, actions)),
            ),
    );

    if let Some(toast) = &model.toast {
        root = root.child(
            row()
                .key("manual-toast")
                .w_full()
                .justify_center()
                .child(widgets::toast(toast, theme)),
        );
    }
    root
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::ActionQueue;

    #[test]
    fn app_model_round_trips_mobile_json_field_names() {
        let json = r#"{
            "screen":"home","title":"InstantJPDict","subtitle":"sub","status":"ready",
            "toast":"Copied","dark":true,
            "fab":{"id":"fab-add","type":"button","title":"Add"},
            "nodes":[
                {"id":"sec-1","type":"section","title":"Section","children":[
                    {"id":"btn-1","type":"button","title":"Install","style":"filled"},
                    {"id":"sw-1","type":"switch","title":"Pitch","checked":true},
                    {"id":"sl-1","type":"slider","title":"Delay","value":"0.5","min":0.0,"max":1.0,"step":0.1}
                ]},
                {"id":"chip-1","type":"chip","value":"EN","selected":true},
                {"id":"prog-1","type":"progress","title":"Loading","progress":0.4}
            ],
            "modal":{"id":"confirm","type":"row","title":"Remove?","compact":true},
            "manual":null
        }"#;
        let model: AppUiModel = serde_json::from_str(json).unwrap();
        assert_eq!(model.screen, "home");
        assert_eq!(model.nodes.len(), 3);
        assert_eq!(model.nodes[0].kind, "section");
        assert_eq!(model.nodes[0].children[0].title, "Install");
        assert_eq!(model.nodes[2].progress, 0.4);
        assert_eq!(model.fab.as_ref().unwrap().id, "fab-add");
        let back = serde_json::to_string(&model).unwrap();
        let round: AppUiModel = serde_json::from_str(&back).unwrap();
        assert_eq!(model, round);
    }

    #[test]
    fn app_action_serde_round_trips() {
        let a = AppAction::Click { id: "btn-1".into() };
        let j = serde_json::to_string(&a).unwrap();
        assert!(j.contains("\"action\":\"click\""));
        assert_eq!(serde_json::from_str::<AppAction>(&j).unwrap(), a);
        let v = AppAction::ClickValue {
            id: "sl-1".into(),
            value: 0.5,
        };
        let j = serde_json::to_string(&v).unwrap();
        assert_eq!(serde_json::from_str::<AppAction>(&j).unwrap(), v);
    }

    struct AppState {
        model: AppUiModel,
        env: AppUiEnv,
        actions: ActionSink<AppAction>,
    }

    fn app_screen(s: &AppState, _cx: &mut rune::Cx<AppState>) -> El {
        app_view(&s.model, &s.env, None, &s.actions)
    }

    fn sample_model() -> AppUiModel {
        AppUiModel {
            title: "InstantJPDict".into(),
            subtitle: "sub".into(),
            status: "ready".into(),
            toast: Some("Copied".into()),
            dark: false,
            fab: Some(AppNode::new("fab-add", "button").with_title("Add")),
            nodes: vec![
                AppNode::new("sec", "section")
                    .with_title("Section")
                    .with_children(vec![
                        AppNode::new("btn-filled", "button")
                            .with_title("Filled")
                            .with_value("Go"),
                        AppNode::new("btn-outlined", "button")
                            .with_title("Outlined")
                            .with_value("Outlined"),
                        AppNode::new("sw", "switch")
                            .with_title("Pitch")
                            .with_subtitle("Show pitch accent"),
                        AppNode::new("radio", "radio").with_title("Radio"),
                        AppNode::new("row", "row")
                            .with_title("Row")
                            .with_trailing("chevron"),
                        AppNode::new("slider", "slider")
                            .with_title("Delay")
                            .with_subtitle("0.3s")
                            .with_value("0.5"),
                        AppNode::new("chip", "chip")
                            .with_value("EN")
                            .with_children(vec![]),
                        AppNode::new("prog", "progress")
                            .with_title("Loading")
                            .with_value("0.4"),
                        AppNode::new("disc", "disclosure")
                            .with_title("Advanced"),
                        AppNode::new("sp", "spacer"),
                        AppNode::new("div", "divider"),
                    ]),
                AppNode::new("sec2", "card").with_children(vec![AppNode::new("text", "text")
                    .with_title("hello")
                    .with_value("hello")]),
            ],
            modal: None,
            manual: None,
            ..Default::default()
        }
    }

    #[test]
    fn app_view_renders_all_node_kinds_and_emits_clicks() {
        let (sink, queue): (ActionSink<AppAction>, ActionQueue<AppAction>) =
            ActionSink::queue();
        let state = AppState {
            model: sample_model(),
            env: AppUiEnv::default(),
            actions: sink,
        };
        let mut rt = rune::Runtime::new(
            state,
            app_screen,
            (411.0, 914.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("app-root").is_some());
        assert!(rt.find("btn-filled").is_some());
        assert!(rt.find("sw").is_some());
        assert!(rt.find("prog").is_some());
        rt.click("btn-filled");
        rt.click("fab-add");
        assert_eq!(
            queue.take(),
            vec![
                AppAction::Click {
                    id: "btn-filled".into()
                },
                AppAction::Click {
                    id: "fab-add".into()
                },
            ]
        );
    }

    #[test]
    fn app_modal_renders_scrim_and_card() {
        let mut model = sample_model();
        model.modal = Some(
            AppNode::new("confirm", "text")
                .with_title("Remove dictionary?")
                .with_children(vec![AppNode::new("ok", "button").with_title("Remove")]),
        );
        let state = AppState {
            model,
            env: AppUiEnv::default(),
            actions: ActionSink::noop(),
        };
        let mut rt = rune::Runtime::new(
            state,
            app_screen,
            (411.0, 914.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("modal-confirm").is_some());
        assert!(rt.find("modal-close-confirm").is_some());
    }

    #[test]
    fn manual_view_uses_host_field_and_layout() {
        let model = AppUiModel {
            title: "Manual".into(),
            manual: Some(ManualUi {
                query: "食べる".into(),
                hint: "Search".into(),
                en_to_jp: false,
                loading: true,
            }),
            nodes: vec![AppNode::new("res", "card").with_children(vec![
                AppNode::new("res-text", "text").with_title("result"),
            ])],
            ..Default::default()
        };
        let (sink, queue): (ActionSink<AppAction>, ActionQueue<AppAction>) =
            ActionSink::queue();
        let state = AppState {
            model,
            env: AppUiEnv {
                safe_area: [24.0, 0.0, 12.0, 0.0],
                keyboard_inset: 200.0,
            },
            actions: sink,
        };
        let mut rt = rune::Runtime::new(
            state,
            app_screen,
            (411.0, 914.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("manual-root").is_some());
        assert!(rt.find("manual-query").is_some());
        assert!(rt.find("manual-results").is_some());
        rt.click("manual-submit");
        rt.click("manual-mode-en");
        rt.click("manual-back");
        assert_eq!(
            queue.take(),
            vec![
                AppAction::Click {
                    id: "manual:submit".into()
                },
                AppAction::Click {
                    id: "manual:mode:en".into()
                },
                AppAction::Click {
                    id: "manual:back".into()
                },
            ]
        );
    }
}
