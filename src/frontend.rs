//! Frontend launcher window, rendered with Rune and the shared mobile visual
//! language via `jpdict-ui`.

use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use anyhow::anyhow;
use rune::{canvas, col, el, row, text, AppSpec, Color, Cx, El, LineCap, ScrollSpec, Shape};

use crate::settings_window::{SettingsHost, SettingsWindow};
use jpdict_core::app_settings::AppSettings;
use jpdict_core::data::db::DictionaryDatabase;
use jpdict_ui::theme::{self, radius, typography};
use jpdict_ui::widgets;

const NOTICES: &str = include_str!("../NOTICES.md");
const LICENCE_INDEX: &str = include_str!("../assets/licenses/INDEX.txt");

#[derive(Clone, Copy, PartialEq, Eq)]
enum Screen {
    Menu,
    Settings,
    Wizard,
    Licences,
}

pub struct FrontendApp {
    db: Arc<DictionaryDatabase>,
    data_dir: PathBuf,
    app_settings: AppSettings,
    screen: Screen,
    settings: Option<SettingsWindow>,
    drop_error: Option<String>,
}

impl FrontendApp {
    pub fn new(db: Arc<DictionaryDatabase>, data_dir: PathBuf) -> Self {
        let mut app_settings = AppSettings::load(&data_dir);
        let has_dictionary = db
            .get_all_dictionaries()
            .map(|dicts| dicts.iter().any(|dict| !dict.built_in))
            .unwrap_or(false);

        // Returning users (or an install that completed before the wizard was
        // dismissed) skip the wizard permanently.
        if !app_settings.first_run_complete && has_dictionary {
            app_settings.first_run_complete = true;
            if let Err(e) = app_settings.save(&data_dir) {
                eprintln!("[Frontend] Failed to save first-run state: {e}");
            }
        }
        let show_wizard = !app_settings.first_run_complete && !has_dictionary;

        let mut app = Self {
            db,
            data_dir,
            app_settings,
            screen: if show_wizard {
                Screen::Wizard
            } else {
                Screen::Menu
            },
            settings: None,
            drop_error: None,
        };
        if show_wizard {
            app.settings = Some(SettingsWindow::new(
                Arc::clone(&app.db),
                app.app_settings.clone(),
            ));
        }
        app
    }

    /// Open one OCR window per dropped image. Each window is a separate
    /// process so the launcher stays usable and the new viewer keeps its own
    /// image-sized window.
    fn open_dropped_images(&mut self, files: &[PathBuf]) {
        self.drop_error = None;
        let exe = std::env::var_os("APPIMAGE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::current_exe().ok())
            .unwrap_or_else(|| PathBuf::from("instantjpdict"));
        for path in files {
            println!("[Drop] opening OCR window for {}", path.display());
            match Command::new(&exe).arg(path).spawn() {
                Ok(mut child) => {
                    std::thread::spawn(move || {
                        let _ = child.wait();
                    });
                }
                Err(e) => {
                    self.drop_error = Some(format!(
                        "Could not open {}: {e}",
                        path.file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| path.display().to_string())
                    ));
                }
            }
        }
    }

    /// Fallback for sessions whose window system does not deliver file drags.
    fn pick_images(&mut self) {
        if let Some(files) = rfd::FileDialog::new()
            .add_filter("Images", &["png", "jpg", "jpeg", "jxl", "webp"])
            .pick_files()
        {
            self.open_dropped_images(&files);
        }
    }

    fn open_settings(&mut self) {
        if self.settings.is_none() {
            self.settings = Some(SettingsWindow::new(
                Arc::clone(&self.db),
                self.app_settings.clone(),
            ));
        }
        self.screen = Screen::Settings;
    }

    fn back_to_menu(&mut self) {
        self.screen = Screen::Menu;
    }

    fn complete_first_run(&mut self) {
        self.app_settings.first_run_complete = true;
        if let Err(e) = self.app_settings.save(&self.data_dir) {
            eprintln!("[Frontend] Failed to save first-run state: {e}");
        }
        if let Some(settings) = self.settings.as_mut() {
            settings.refresh_now();
        }
        self.screen = Screen::Menu;
    }

    fn poll(&mut self) -> bool {
        let mut changed = false;
        if let Some(sw) = self.settings.as_mut() {
            changed |= sw.poll();
            if sw.app_settings() != &self.app_settings {
                self.app_settings = sw.app_settings().clone();
                if let Err(e) = self.app_settings.save(&self.data_dir) {
                    eprintln!("[Frontend] Failed to save settings: {e}");
                }
                changed = true;
            }
        }
        changed
    }
}

impl SettingsHost for FrontendApp {
    fn settings_window(&self) -> &SettingsWindow {
        self.settings
            .as_ref()
            .expect("settings screen is only shown with a settings window")
    }
    fn settings_window_mut(&mut self) -> &mut SettingsWindow {
        self.settings
            .as_mut()
            .expect("settings screen is only shown with a settings window")
    }
    fn finish_wizard(&mut self) {
        self.complete_first_run();
    }
}

fn app_view(s: &FrontendApp, _cx: &mut Cx<FrontendApp>) -> El {
    let theme = theme::app_theme(true);
    let root = match s.screen {
        Screen::Menu => menu_view(s, theme),
        Screen::Wizard => {
            let body = s
                .settings
                .as_ref()
                .map(|w| w.wizard_view::<FrontendApp>())
                .unwrap_or_else(|| text("Setup unavailable").color(theme.text_secondary));
            col().w_full().h_full().fill(theme.bg).child(body)
        }
        Screen::Settings => {
            let body = s
                .settings
                .as_ref()
                .map(|w| w.view::<FrontendApp>())
                .unwrap_or_else(|| text("Settings unavailable").color(theme.text_secondary));
            col()
                .w_full()
                .h_full()
                .fill(theme.bg)
                .child(
                    row()
                        .w_full()
                        .px(14.0)
                        .py(10.0)
                        .center_y()
                        .child(back_button(theme, "← Back to Menu", |s: &mut FrontendApp| {
                            s.back_to_menu()
                        })),
                )
                .child(el().w_full().grow(1.0).min_h(0.0).child(body))
        }
        Screen::Licences => licences_view(theme, |s: &mut FrontendApp| s.back_to_menu()),
    };

    root.accepts_extensions(&["jpg", "jpeg", "png", "jxl", "webp"])
        .on_drop_files(|s: &mut FrontendApp, files, _tx| s.open_dropped_images(files))
}

fn menu_view(s: &FrontendApp, theme: theme::Theme) -> El {
    let accent = theme::app_accent(0, true);
    let title = text("Instant JP Dict")
        .font(typography::APP_TITLE)
        .color(theme.text);
    let subtitle = text("Japanese OCR overlay & dictionary lookup")
        .font(typography::BODY)
        .color(theme.text_secondary);

    let settings_btn = menu_button(theme, accent, "Settings", true, |s: &mut FrontendApp| {
        s.open_settings()
    });
    let licences_btn = menu_button(
        theme,
        accent,
        "About & Licences",
        false,
        |s: &mut FrontendApp| {
            s.screen = Screen::Licences;
        },
    );

    let mut menu = col()
        .w_full()
        .h_full()
        .padding(24.0)
        .gap(10.0)
        .fill(theme.bg)
        .child(title)
        .child(subtitle)
        .child(widgets::spacer(8.0))
        .child(settings_btn)
        .child(licences_btn)
        .child(drop_hint(theme, |s: &mut FrontendApp| s.pick_images()));

    if let Some(error) = &s.drop_error {
        menu = menu.child(
            text(error.clone())
                .font(typography::BODY)
                .color(theme::error_color())
                .wrap()
                .w_full(),
        );
    }
    menu
}

/// A small drag-and-drop affordance under the action buttons. Clicking it
/// opens a file picker, which also works on Wayland.
fn drop_hint(theme: theme::Theme, on_press: fn(&mut FrontendApp)) -> El {
    let icon = canvas(
        Shape::new()
            .line([12.0, 4.0], [12.0, 15.0], 2.0, LineCap::Round, theme.text_secondary)
            .line([8.0, 11.0], [12.0, 15.0], 2.0, LineCap::Round, theme.text_secondary)
            .line([16.0, 11.0], [12.0, 15.0], 2.0, LineCap::Round, theme.text_secondary)
            .line([5.0, 19.0], [19.0, 19.0], 2.0, LineCap::Round, theme.text_secondary)
            .view_box(24.0, 24.0),
    )
    .size(28.0, 28.0);

    el().key("drop_hint")
        .role("button")
        .label("Drop or choose an image to OCR")
        .w_full()
        .min_h(72.0)
        .padding(12.0)
        .radius(radius::CARD)
        .fill(theme.card)
        .border(1.0, theme.card_border)
        .hover(theme.hover)
        .press(theme.press)
        .cursor(rune::Cursor::Pointer)
        .on_press(on_press)
        .child(
            col()
                .w_full()
                .items_center()
                .gap(6.0)
                .child(icon)
                .child(
                    text("Drop an image or click to choose one")
                        .font(typography::BODY)
                        .color(theme.text_secondary),
                ),
        )
}

fn menu_button(
    theme: theme::Theme,
    accent: Color,
    label: &'static str,
    primary: bool,
    on_press: fn(&mut FrontendApp),
) -> El {
    let fill = if primary { accent } else { theme.control_off };
    let mut b = el()
        .key(label)
        .role("button")
        .label(label)
        .w_full()
        .min_h(theme::control::BUTTON_MIN_HEIGHT)
        .padding(12.0)
        .radius(radius::BUTTON)
        .fill(fill)
        .hover(theme.hover)
        .press(theme.press)
        .cursor(rune::Cursor::Pointer)
        .center()
        .on_press(on_press);
    if !primary {
        b = b.border(1.0, theme.card_border);
    }
    b.child(
        text(label)
            .font(typography::BUTTON_STRONG)
            .color(if primary { theme.knob } else { theme.text }),
    )
}

fn back_button(
    theme: theme::Theme,
    label: &'static str,
    on_press: fn(&mut FrontendApp),
) -> El {
    el().role("button")
        .label(label)
        .px(12.0)
        .py(8.0)
        .radius(radius::BUTTON)
        .fill(theme.control_off)
        .hover(theme.hover)
        .cursor(rune::Cursor::Pointer)
        .on_press(on_press)
        .child(
            text(label.to_string())
                .font(typography::BODY)
                .color(theme.text),
        )
}

fn licences_view(theme: theme::Theme, on_back: fn(&mut FrontendApp)) -> El {
    let notices = widgets::card_section(
        Some("Notices (NOTICES.md)"),
        &theme,
        vec![
            text(NOTICES.to_string())
                .font(typography::SECTION)
                .color(theme.text_secondary)
                .w_full()
                .wrap(),
        ],
    );
    let index = widgets::card_section(
        Some("Bundled licence index (assets/licenses/INDEX.txt)"),
        &theme,
        vec![
            text(LICENCE_INDEX.to_string())
                .font(typography::SECTION)
                .color(theme.text_secondary)
                .w_full()
                .wrap(),
        ],
    );
    col()
        .w_full()
        .h_full()
        .fill(theme.bg)
        .padding(16.0)
        .gap(12.0)
        .child(
            row()
                .w_full()
                .items_center()
                .gap(10.0)
                .child(back_button(theme, "← Back to Menu", on_back))
                .child(
                    text("About & Licences")
                        .font(typography::TITLE)
                        .color(theme.text)
                        .grow(1.0),
                ),
        )
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .gap(12.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(notices)
                .child(index),
        )
}

fn app_poll(s: &mut FrontendApp, _t: f64, tx: &mut rune::Tx) -> bool {
    // Keep polling settings import/install progress and slider drags.
    tx.wake_after(Duration::from_millis(100));
    s.poll()
}

fn app_key(s: &mut FrontendApp, e: &rune::KeyEvent, _tx: &mut rune::Tx) -> bool {
    if matches!(s.screen, Screen::Settings | Screen::Wizard | Screen::Licences)
        && matches!(e.key, rune::Key::Escape)
    {
        if s.screen == Screen::Wizard {
            s.complete_first_run();
        } else {
            s.back_to_menu();
        }
        return true;
    }
    false
}

pub fn run(db: Arc<DictionaryDatabase>, data_dir: PathBuf) -> anyhow::Result<()> {
    static FONTS: &[&[u8]] = &jpdict_ui::fonts::FONTS;
    let face = AppSettings::load(&data_dir).overlay_font;
    let spec = AppSpec::<FrontendApp> {
        title: "Instant JP Dict".into(),
        size: (560.0, 420.0),
        fonts: FONTS,
        families: jpdict_ui::fonts::families_for(face),
        poll: Some(app_poll),
        on_key: Some(app_key),
        ..AppSpec::new(
            "Instant JP Dict",
            (560.0, 420.0),
            || unreachable!("FrontendApp is built by App::init"),
            app_view,
        )
    };
    rune::App::new(spec)
        .init(move || FrontendApp::new(db, data_dir))
        .try_run()
        .map_err(|e| anyhow!(e))
}
