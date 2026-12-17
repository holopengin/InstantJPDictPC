//! Settings/management window for dictionary import and configuration,
//! rendered with Rune and the shared mobile visual language via `jpdict-ui`.

use std::cell::RefCell;
use std::io::Write;
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use rune::{col, el, row, text, Color, El, ScrollSpec, Tx};

use jpdict_core::app_settings::AppSettings;
use jpdict_core::data::bookmarks::{self, Bookmark};
use jpdict_core::data::catalog::{self, CatalogEntry};
use jpdict_core::data::db::DictionaryDatabase;
use jpdict_core::data::importer::{DictionaryImporter, ImportOptions, ImportProgress};
use jpdict_core::data::models::DictionaryMeta;
use jpdict_core::models::BookmarkKey;
use jpdict_core::overlay_font::FontFace;

use jpdict_ui::theme::{self, radius, typography};
use jpdict_ui::widgets;

use crate::capture;

/// Message type for the settings window.
#[derive(Debug, Clone)]
pub enum SettingsMessage {
    ImportDictionary,
    ImportDone(Result<usize, String>),
    /// #71: one-click install of a catalog entry (download, verify, import).
    InstallCatalog(String),
    InstallDone(Result<usize, String>),
    RefreshStatus,
    DeleteDictionary(i64),
    ToggleEnabled(i64, bool),
    MoveUp(i64),
    MoveDown(i64),
    SetFuriganaFilter(bool),
    SetPitchAccent(bool),
    SetFontFace(FontFace),
    SetShowDiffButton(bool),
    SetDoubleTapZoom(bool),
    SetBlankGaps(bool),
    SetOverlayScreenshotAlpha(f32),
    SetScreenTextMode(String),
    SetDetThresh(f32),
    SetDetUnclip(f32),
    SetXOvelap(f32),
    SetRecSquish(f32),
    SetDetRotated(bool),
    SetBoxPlacementCap(bool),
    SetDetLongSide(f32),
    SetCrosshairGap(f32),
    SetGamepadLayoutSwap(bool),
    SetGamepadGlobalShortcut(bool),
    SetGamepadDelay(f32),
    SetGamepadRate(f32),
    RebuildGlossIndex,
    RemoveBookmark(BookmarkKey),
    ExportBookmarks,
    SetupCaptureShortcut,
    CopyCaptureCommand,
    OpenCaptureShortcutSettings,
}

/// Progress of a catalog install: the download phase, then the import phase
/// (whose `DONE:`/`ERROR:` sentinel marks completion, like the file picker).
#[derive(Debug, Clone)]
enum InstallProgress {
    Download { written: u64, total: u64 },
    Import(ImportProgress),
}

fn all_dictionaries(db: &DictionaryDatabase) -> Vec<DictionaryMeta> {
    db.get_all_dictionaries().unwrap_or_default()
}

/// A view can be hosted by the frontend app or by a standalone settings
/// window, so its handlers ask the host for the window they edit.
pub trait SettingsHost: 'static {
    fn settings_window(&self) -> &SettingsWindow;
    fn settings_window_mut(&mut self) -> &mut SettingsWindow;
    /// Leave the first-run wizard (or open the main menu after it).
    fn finish_wizard(&mut self);
}

pub struct SettingsWindow {
    db: Arc<DictionaryDatabase>,
    /// Snapshot of the persisted app settings (rendered by the settings
    /// sections). The frontend owns the file and saves changes; this copy is
    /// updated by the `SettingsMessage` setters.
    pub app_settings: AppSettings,
    entry_count: usize,
    dictionaries: Vec<DictionaryMeta>,
    bookmarks: Vec<Bookmark>,
    status_text: String,
    capture_shortcut: Option<String>,
    busy: bool,

    // Import progress
    import_running: bool,
    import_progress: Option<ImportProgress>,
    import_shared: Arc<Mutex<Option<ImportProgress>>>,
    import_join_handle: Option<std::thread::JoinHandle<Result<usize, String>>>,

    // Catalog install progress (#71)
    catalog: &'static [CatalogEntry],
    install_running: bool,
    install_entry: Option<String>,
    install_progress: Option<InstallProgress>,
    install_shared: Arc<Mutex<Option<InstallProgress>>>,
    install_join_handle: Option<std::thread::JoinHandle<Result<usize, String>>>,

    /// Slider widgets report through a small queue drained on the next poll
    /// (the shared widget primitive takes a stateless callback).
    pending: Rc<RefCell<Vec<SettingsMessage>>>,
}

impl SettingsWindow {
    pub fn new(db: Arc<DictionaryDatabase>, app_settings: AppSettings) -> Self {
        let mut window = Self {
            db: Arc::clone(&db),
            app_settings,
            entry_count: 0,
            dictionaries: Vec::new(),
            bookmarks: Vec::new(),
            status_text: String::new(),
            capture_shortcut: capture::capture_shortcut_status(),
            busy: false,
            import_running: false,
            import_progress: None,
            import_shared: Arc::new(Mutex::new(None)),
            import_join_handle: None,
            catalog: catalog::entries(),
            install_running: false,
            install_entry: None,
            install_progress: None,
            install_shared: Arc::new(Mutex::new(None)),
            install_join_handle: None,
            pending: Rc::new(RefCell::new(Vec::new())),
        };
        window.refresh();
        window
    }

    pub fn app_settings(&self) -> &AppSettings {
        &self.app_settings
    }

    fn refresh(&mut self) {
        self.entry_count = self.db.get_entry_count().unwrap_or(0) as usize;
        self.dictionaries = all_dictionaries(&self.db);
        self.bookmarks = bookmarks::sort_bookmarks(
            &bookmarks::list_bookmarks(&self.db).unwrap_or_default(),
            true,
        );
    }

    /// Re-query the database before the host leaves a screen that was showing
    /// this window, so a background bundled install is reflected next time.
    pub fn refresh_now(&mut self) {
        self.refresh();
    }

    /// Called once per frame by the host. Polls the worker threads and
    /// returns true when something on screen changed.
    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        let pending = std::mem::take(&mut *self.pending.borrow_mut());
        for message in pending {
            self.handle(message);
            changed = true;
        }
        if self.import_running {
            let progress = self.import_shared.lock().unwrap().clone();
            if let Some(p) = progress {
                let done =
                    p.current_file.starts_with("DONE:") || p.current_file.starts_with("ERROR:");
                if done {
                    self.import_running = false;
                    self.busy = false;
                    self.import_progress = None;
                    *self.import_shared.lock().unwrap() = None;
                    self.import_join_handle = None;
                    let result = if let Some(count) = p.current_file.strip_prefix("DONE:") {
                        Ok(count.parse().unwrap_or(0))
                    } else {
                        Err(p
                            .current_file
                            .strip_prefix("ERROR:")
                            .unwrap_or("Unknown error")
                            .to_string())
                    };
                    self.handle(SettingsMessage::ImportDone(result));
                } else {
                    self.import_progress = Some(p);
                }
                changed = true;
            }
        }
        if self.install_running {
            let progress = self.install_shared.lock().unwrap().clone();
            if let Some(p) = progress {
                let done = match &p {
                    InstallProgress::Import(ip) => {
                        ip.current_file.starts_with("DONE:")
                            || ip.current_file.starts_with("ERROR:")
                    }
                    _ => false,
                };
                if done {
                    self.install_running = false;
                    self.busy = false;
                    self.install_entry = None;
                    self.install_join_handle = None;
                    self.install_progress = None;
                    *self.install_shared.lock().unwrap() = None;
                    let result = match p {
                        InstallProgress::Import(ip) => {
                            if let Some(count) = ip.current_file.strip_prefix("DONE:") {
                                Ok(count.parse().unwrap_or(0))
                            } else {
                                Err(ip
                                    .current_file
                                    .strip_prefix("ERROR:")
                                    .unwrap_or("Unknown error")
                                    .to_string())
                            }
                        }
                        _ => Err("Install finished without a result".to_string()),
                    };
                    self.handle(SettingsMessage::InstallDone(result));
                } else {
                    self.install_progress = Some(p);
                }
                changed = true;
            }
        }
        changed
    }

    pub fn handle(&mut self, message: SettingsMessage) {
        match message {
            SettingsMessage::ImportDone(result) => match result {
                Ok(count) => {
                    self.status_text = format!("Imported {} entries", group_digits(count));
                    self.refresh();
                }
                Err(e) => {
                    self.status_text = if e == "No file selected" {
                        "Import cancelled".to_string()
                    } else {
                        format!("Error: {e}")
                    };
                }
            },
            SettingsMessage::InstallDone(result) => match result {
                Ok(count) => {
                    self.status_text = format!("Installed {} entries", group_digits(count));
                    self.refresh();
                }
                Err(e) => self.status_text = format!("Install failed: {e}"),
            },
            SettingsMessage::RefreshStatus => {
                self.refresh();
                self.status_text = "Dictionary list refreshed".to_string();
            }
            SettingsMessage::DeleteDictionary(id) => {
                if self.busy {
                    return;
                }
                if self.dictionaries.iter().any(|d| d.id == id && d.built_in) {
                    self.status_text = "Bundled dictionaries cannot be deleted".to_string();
                    return;
                }
                if let Err(e) = self.db.delete_dictionary(id) {
                    self.status_text = format!("Delete failed: {e}");
                } else {
                    self.status_text = "Dictionary deleted".to_string();
                    self.refresh();
                }
            }
            SettingsMessage::ToggleEnabled(id, enabled) => {
                if self.busy {
                    return;
                }
                if let Err(e) = self.db.set_dictionary_enabled(id, enabled) {
                    eprintln!("Error toggling dictionary {id}: {e}");
                    self.status_text = format!("Error: {e}");
                }
                self.refresh();
            }
            SettingsMessage::MoveUp(id) => {
                if !self.busy {
                    self.swap_priority(id, true);
                    self.refresh();
                }
            }
            SettingsMessage::MoveDown(id) => {
                if !self.busy {
                    self.swap_priority(id, false);
                    self.refresh();
                }
            }
            SettingsMessage::SetFuriganaFilter(enabled) => {
                self.app_settings.furigana_filter = enabled;
            }
            SettingsMessage::SetPitchAccent(enabled) => {
                self.app_settings.pitch_accent = enabled;
            }
            SettingsMessage::SetFontFace(face) => {
                self.app_settings.overlay_font = face;
            }
            SettingsMessage::SetShowDiffButton(enabled) => {
                self.app_settings.show_overlay_diff_button = enabled;
            }
            SettingsMessage::SetDoubleTapZoom(enabled) => {
                self.app_settings.double_tap_zoom = enabled;
            }
            SettingsMessage::SetBlankGaps(enabled) => {
                self.app_settings.blank_gaps = enabled;
            }
            SettingsMessage::SetOverlayScreenshotAlpha(alpha) => {
                self.app_settings.overlay_screenshot_alpha = alpha.clamp(0.1, 1.0);
            }
            SettingsMessage::SetScreenTextMode(mode) => {
                if matches!(mode.as_str(), "ocr" | "auto" | "nodes") {
                    self.app_settings.screen_text_mode = mode;
                }
            }
            SettingsMessage::SetDetThresh(value) => {
                self.app_settings.ocr_tuning.det_thresh = value.clamp(0.01, 0.99);
            }
            SettingsMessage::SetDetUnclip(value) => {
                self.app_settings.ocr_tuning.det_unclip = value.clamp(0.0, 5.0);
            }
            SettingsMessage::SetXOvelap(value) => {
                self.app_settings.ocr_tuning.x_overlap = value.clamp(0.0, 1.0);
            }
            SettingsMessage::SetRecSquish(value) => {
                self.app_settings.ocr_tuning.rec_squish = value.clamp(0.2, 1.0);
            }
            SettingsMessage::SetDetRotated(enabled) => {
                self.app_settings.ocr_tuning.det_rotated = enabled;
            }
            SettingsMessage::SetBoxPlacementCap(enabled) => {
                self.app_settings.ocr_tuning.box_placement_cap = enabled;
            }
            SettingsMessage::SetDetLongSide(value) => {
                self.app_settings.ocr_tuning.det_long_side = (value.round() as i32).clamp(320, 4096);
            }
            SettingsMessage::SetCrosshairGap(value) => {
                self.app_settings.ocr_tuning.crosshair_gap = value.clamp(0.0, 0.2);
            }
            SettingsMessage::SetGamepadLayoutSwap(enabled) => {
                self.app_settings.gamepad.layout_swap = enabled;
            }
            SettingsMessage::SetGamepadGlobalShortcut(enabled) => {
                self.app_settings.gamepad.global_shortcut_enabled = enabled;
            }
            SettingsMessage::SetGamepadDelay(value) => {
                self.app_settings.gamepad.delay_ms = (value.round() as i32).clamp(100, 1000);
            }
            SettingsMessage::SetGamepadRate(value) => {
                self.app_settings.gamepad.rate_hz = (value.round() as i32).clamp(1, 60);
            }
            SettingsMessage::RebuildGlossIndex => {
                if self.busy {
                    return;
                }
                match jpdict_core::data::gloss::rebuild_gloss_index(&self.db) {
                    Ok(()) => {
                        self.status_text = "Rebuilt English gloss index".to_string();
                        self.refresh();
                    }
                    Err(e) => self.status_text = format!("Gloss index rebuild failed: {e}"),
                }
            }
            SettingsMessage::RemoveBookmark(key) => {
                if self.busy {
                    return;
                }
                match bookmarks::remove_bookmark(&self.db, &key) {
                    Ok(true) => {
                        self.status_text = format!("Removed bookmark {}", key.kanji);
                        self.refresh();
                    }
                    Ok(false) => self.status_text = "Bookmark not found".to_string(),
                    Err(e) => self.status_text = format!("Remove failed: {e}"),
                }
            }
            SettingsMessage::ExportBookmarks => {
                let rows = bookmarks::sort_bookmarks(
                    &bookmarks::list_bookmarks(&self.db).unwrap_or_default(),
                    true,
                );
                let csv = bookmarks::bookmarks_csv(&rows);
                let default_name = bookmarks::bookmark_csv_file_name(bookmarks::now_millis());
                let target = rfd::FileDialog::new()
                    .add_filter("CSV", &["csv"])
                    .set_file_name(&default_name)
                    .save_file();
                self.status_text = match target {
                    Some(path) => match std::fs::write(&path, csv) {
                        Ok(()) => format!("Exported {} bookmark(s)", rows.len()),
                        Err(e) => format!("Export failed: {e}"),
                    },
                    None => "Export cancelled".to_string(),
                };
            }
            SettingsMessage::SetupCaptureShortcut => match capture::setup_capture_shortcut() {
                Ok(setup) => {
                    self.capture_shortcut = setup.shortcut.clone();
                    self.status_text = match (&setup.shortcut, setup.live) {
                        (Some(combo), true) => format!("Window capture ready on {combo}"),
                        (Some(combo), false) => {
                            format!("Saved {combo}; log out and back in to activate it")
                        }
                        (None, _) => setup
                            .note
                            .clone()
                            .unwrap_or_else(|| "No shortcut registered".to_string()),
                    };
                    if let (Some(note), true) = (setup.note, setup.live) {
                        self.status_text.push_str(&format!(". {note}"));
                    }
                }
                Err(e) => self.status_text = format!("Capture setup failed: {e}"),
            },
            SettingsMessage::CopyCaptureCommand => {
                let command = capture::capture_command();
                self.status_text = match copy_to_clipboard(&command) {
                    Ok(()) => format!("Copied: {command}"),
                    Err(e) => format!("Could not copy ({e}). Command: {command}"),
                };
            }
            SettingsMessage::OpenCaptureShortcutSettings => {
                let _ = copy_to_clipboard(&capture::capture_command());
                self.status_text = match open_capture_shortcut_settings() {
                    Ok(()) => "Opened Keyboard Shortcuts. Paste the command and choose a key"
                        .to_string(),
                    Err(e) => format!("Could not open System Settings: {e}"),
                };
            }
            SettingsMessage::ImportDictionary => self.start_import(),
            SettingsMessage::InstallCatalog(id) => self.start_install(id),
        }
    }

    fn start_import(&mut self) {
        if self.busy {
            return;
        }
        self.status_text = "Selecting file...".to_string();
        self.import_progress = None;
        *self.import_shared.lock().unwrap() = None;

        let db = Arc::clone(&self.db);
        let shared = Arc::clone(&self.import_shared);

        let join_handle = std::thread::spawn(move || -> Result<usize, String> {
            let path = rfd::FileDialog::new()
                .add_filter("ZIP files", &["zip"])
                .pick_file();

            let path = match path {
                Some(p) => p,
                None => return Err("No file selected".to_string()),
            };

            let importer = DictionaryImporter::new(&db);
            let shared_for_cb = Arc::clone(&shared);
            let cb = Box::new(move |p: ImportProgress| {
                *shared_for_cb.lock().unwrap() = Some(p);
            });

            let result = importer
                .import_zip(path, Some(cb))
                .map_err(|e| e.to_string());

            let final_progress = match &result {
                Ok(count) => ImportProgress {
                    entries_imported: *count,
                    banks_done: 0,
                    banks_total: 0,
                    current_file: format!("DONE:{count}"),
                },
                Err(e) => ImportProgress {
                    entries_imported: 0,
                    banks_done: 0,
                    banks_total: 0,
                    current_file: format!("ERROR:{e}"),
                },
            };
            *shared.lock().unwrap() = Some(final_progress);
            result
        });

        self.import_running = true;
        self.busy = true;
        self.import_join_handle = Some(join_handle);
    }

    fn start_install(&mut self, id: String) {
        if self.busy {
            return;
        }
        let Some(entry) = self.catalog.iter().find(|e| e.id == id).cloned() else {
            return;
        };
        self.status_text = format!("Downloading {}...", entry.name);
        self.install_progress = None;
        *self.install_shared.lock().unwrap() = None;
        println!(
            "[Catalog] Installing '{}' from {} ({})",
            entry.name, entry.source, entry.license
        );

        let db = Arc::clone(&self.db);
        let shared = Arc::clone(&self.install_shared);
        let name = entry.name.clone();

        let join_handle = std::thread::spawn(move || -> Result<usize, String> {
            let dest = unique_download_path(&entry.id);
            let result = (|| -> Result<usize, String> {
                {
                    let shared = Arc::clone(&shared);
                    let mut on_progress = move |written: u64, total: u64| {
                        *shared.lock().unwrap() =
                            Some(InstallProgress::Download { written, total });
                    };
                    jpdict_core::data::download::download_verified(&entry, &dest, &mut on_progress)
                        .map_err(|e| format!("{e:#}"))?;
                }

                let importer = DictionaryImporter::new(&db);
                let shared_for_cb = Arc::clone(&shared);
                let cb = Box::new(move |p: ImportProgress| {
                    *shared_for_cb.lock().unwrap() = Some(InstallProgress::Import(p));
                });
                importer
                    .import_zip_with(
                        &dest,
                        Some(cb),
                        ImportOptions {
                            built_in: false,
                            catalog_id: Some(entry.id.clone()),
                        },
                    )
                    .map_err(|e| e.to_string())
            })();
            let _ = std::fs::remove_file(&dest);

            let final_progress = match &result {
                Ok(count) => ImportProgress {
                    entries_imported: *count,
                    banks_done: 0,
                    banks_total: 0,
                    current_file: format!("DONE:{count}"),
                },
                Err(e) => ImportProgress {
                    entries_imported: 0,
                    banks_done: 0,
                    banks_total: 0,
                    current_file: format!("ERROR:{e}"),
                },
            };
            *shared.lock().unwrap() = Some(InstallProgress::Import(final_progress));
            result
        });

        self.install_running = true;
        self.busy = true;
        self.install_entry = Some(name);
        self.install_join_handle = Some(join_handle);
    }

    fn swap_priority(&self, id: i64, up: bool) {
        let dicts = all_dictionaries(&self.db);
        let pos = match dicts.iter().position(|d| d.id == id) {
            Some(p) => p,
            None => return,
        };
        let neighbor_idx = if up {
            if pos == 0 {
                return;
            }
            pos - 1
        } else {
            if pos + 1 >= dicts.len() {
                return;
            }
            pos + 1
        };
        let my_priority = dicts[pos].priority;
        let neighbor_priority = dicts[neighbor_idx].priority;
        let _ = self.db.update_dictionary_priority(id, neighbor_priority);
        let _ = self
            .db
            .update_dictionary_priority(dicts[neighbor_idx].id, my_priority);
    }

    /// The first-run wizard: install a dictionary and optionally register the
    /// capture shortcut before entering the main menu.
    pub fn wizard_view<S: SettingsHost>(&self) -> El {
        let theme = theme::app_theme(true);
        let accent = theme::app_accent(0, true);
        let mut content = col().w_full().h_full().padding(24.0).gap(14.0).fill(theme.bg);

        content = content.child(
            text("Welcome to InstantJPDict")
                .font(typography::APP_TITLE)
                .color(theme.text)
                .wrap()
                .w_full(),
        );
        content = content.child(
            text("Install a dictionary to start looking up Japanese text.")
                .font(typography::BODY)
                .color(theme.text_secondary)
                .wrap()
                .w_full(),
        );
        if !self.status_text.is_empty() {
            content = content.child(status_banner(theme, &self.status_text));
        }
        for extra in self.progress_widgets(theme, accent) {
            content = content.child(extra);
        }

        let mut catalog_children = Vec::new();
        for entry in self.catalog {
            let installed = catalog::is_installed(&self.dictionaries, entry);
            catalog_children.push(catalog_row::<S>(theme, accent, entry, installed, self.busy));
        }
        catalog_children.push(action_button::<S>(
            theme,
            accent,
            "Import Yomitan Dictionary (.zip)",
            !self.busy,
            true,
            |s| {
                s.settings_window_mut()
                    .handle(SettingsMessage::ImportDictionary)
            },
        ));
        content = content.child(section_card(theme, "Dictionaries", catalog_children));

        let capture_children = vec![
            hint(theme, &format!("Command: {}", capture::capture_command())),
            hint(
                theme,
                &match &self.capture_shortcut {
                    Some(combo) => format!("Current shortcut: {combo}"),
                    None => "Current shortcut: not registered yet".to_string(),
                },
            ),
            action_button::<S>(
                theme,
                accent,
                "Set Up Capture Shortcut",
                !self.busy,
                false,
                |s| {
                    s.settings_window_mut()
                        .handle(SettingsMessage::SetupCaptureShortcut)
                },
            ),
            hint(
                theme,
                &format!(
                    "Registers {}, or Ctrl+Alt+S if that key is taken.",
                    capture::DEFAULT_CAPTURE_SHORTCUT
                ),
            ),
        ];
        content = content.child(section_card(theme, "Window Capture", capture_children));

        content = content.child(action_button::<S>(
            theme,
            accent,
            "Continue",
            true,
            true,
            |s| s.finish_wizard(),
        ));

        content
            .scroll(ScrollSpec {
                stick_bottom: false,
            })
            .min_h(0.0)
    }

    /// The settings screen. `S` is the host app, so the same screen works in
    /// the frontend's morphed state and in a standalone settings window.
    pub fn view<S: SettingsHost>(&self) -> El {
        let theme = theme::app_theme(true);
        let accent = theme::app_accent(0, true);
        let status_line = format!(
            "{} {} in {} {}",
            group_digits(self.entry_count),
            if self.entry_count == 1 { "entry" } else { "entries" },
            self.dictionaries.len(),
            if self.dictionaries.len() == 1 {
                "dictionary"
            } else {
                "dictionaries"
            },
        );

        let close_btn = el()
            .key("close")
            .role("button")
            .label("Close")
            .size(36.0, 36.0)
            .radius(18.0)
            .fill(theme.control_off)
            .hover(theme.hover)
            .cursor(rune::Cursor::Pointer)
            .center()
            .on_press(|_: &mut S, tx: &mut Tx| tx.quit())
            .child(
                text("×")
                    .font(rune::TextStyle::new(20.0, 500.0))
                    .color(theme.text),
            );

        let mut content = col()
            .w_full()
            .h_full()
            .padding(24.0)
            .gap(14.0)
            .fill(theme.bg)
            .child(
                row()
                    .w_full()
                    .center_y()
                    .gap(10.0)
                    .child(
                        text("Instant JP Dict")
                            .font(typography::APP_TITLE)
                            .color(theme.text)
                            .grow(1.0),
                    )
                    .child(close_btn),
            )
            .child(
                text(status_line)
                    .font(typography::BODY)
                    .color(theme.text_secondary),
            );

        if !self.status_text.is_empty() {
            content = content.child(status_banner(theme, &self.status_text));
        }
        for extra in self.progress_widgets(theme, accent) {
            content = content.child(extra);
        }

        let mut scroll = col().w_full().grow(1.0).min_h(0.0).gap(14.0);

        // --- Behaviour / overlay settings ---
        let overlay_children = vec![
            switch_row::<S>(
                theme,
                "furigana",
                "Filter furigana (ruby)",
                "Leaves out small ruby text beside kanji. Applies to the next capture.",
                self.app_settings.furigana_filter,
                |s| {
                    let on = !s.settings_window().app_settings.furigana_filter;
                    s.settings_window_mut()
                        .handle(SettingsMessage::SetFuriganaFilter(on));
                },
            ),
            switch_row::<S>(
                theme,
                "pitch",
                "Show pitch accent",
                "Shows the pitch-accent line under headwords. Applies on next launch.",
                self.app_settings.pitch_accent,
                |s| {
                    let on = !s.settings_window().app_settings.pitch_accent;
                    s.settings_window_mut()
                        .handle(SettingsMessage::SetPitchAccent(on));
                },
            ),
            switch_row::<S>(
                theme,
                "serif",
                "Serif font (Noto Serif JP)",
                "Applies to the overlay and dictionary panel on next launch.",
                self.app_settings.overlay_font == FontFace::Serif,
                |s| {
                    let on = s.settings_window().app_settings.overlay_font == FontFace::Serif;
                    s.settings_window_mut()
                        .handle(SettingsMessage::SetFontFace(if on {
                            FontFace::Sans
                        } else {
                            FontFace::Serif
                        }));
                },
            ),
            switch_row::<S>(
                theme,
                "diff_button",
                "Show OCR diff button",
                "Adds the blue/red error-spotting toggle to the overlay.",
                self.app_settings.show_overlay_diff_button,
                |s| {
                    let on = !s.settings_window().app_settings.show_overlay_diff_button;
                    s.settings_window_mut()
                        .handle(SettingsMessage::SetShowDiffButton(on));
                },
            ),
            switch_row::<S>(
                theme,
                "double_tap_zoom",
                "Double-tap zoom",
                "Opt-in touch double-tap zoom in the overlay.",
                self.app_settings.double_tap_zoom,
                |s| {
                    let on = !s.settings_window().app_settings.double_tap_zoom;
                    s.settings_window_mut()
                        .handle(SettingsMessage::SetDoubleTapZoom(on));
                },
            ),
            switch_row::<S>(
                theme,
                "blank_gaps",
                "Clickable blank gaps",
                "Shows placeholder cells where a line appears to have dropped a character.",
                self.app_settings.blank_gaps,
                |s| {
                    let on = !s.settings_window().app_settings.blank_gaps;
                    s.settings_window_mut()
                        .handle(SettingsMessage::SetBlankGaps(on));
                },
            ),
            slider_row(
                theme,
                accent,
                self.pending.clone(),
                "Screenshot opacity",
                self.app_settings.overlay_screenshot_alpha,
                0.2,
                1.0,
                0.05,
                SettingsMessage::SetOverlayScreenshotAlpha,
            ),
            screen_text_mode_row::<S>(theme, accent, &self.app_settings.screen_text_mode),
            hint(
                theme,
                "Desktop captures screenshots (OCR); auto/nodes apply on Android accessibility-tree captures.",
            ),
        ];
        scroll = scroll.child(section_card(theme, "Overlay", overlay_children));

        let ocr_children = vec![
                slider_row(
                    theme,
                    accent,
                    self.pending.clone(),
                    "Detection threshold",
                    self.app_settings.ocr_tuning.det_thresh,
                    0.05,
                    0.95,
                    0.01,
                    SettingsMessage::SetDetThresh,
                ),
                slider_row(
                    theme,
                    accent,
                    self.pending.clone(),
                    "Detection unclip",
                    self.app_settings.ocr_tuning.det_unclip,
                    0.1,
                    2.0,
                    0.05,
                    SettingsMessage::SetDetUnclip,
                ),
                slider_row(
                    theme,
                    accent,
                    self.pending.clone(),
                    "X overlap threshold",
                    self.app_settings.ocr_tuning.x_overlap,
                    0.1,
                    0.9,
                    0.05,
                    SettingsMessage::SetXOvelap,
                ),
                slider_row(
                    theme,
                    accent,
                    self.pending.clone(),
                    "Recognition squish",
                    self.app_settings.ocr_tuning.rec_squish,
                    0.2,
                    1.0,
                    0.05,
                    SettingsMessage::SetRecSquish,
                ),
                slider_row(
                    theme,
                    accent,
                    self.pending.clone(),
                    "Detector long side",
                    self.app_settings.ocr_tuning.det_long_side as f32,
                    480.0,
                    1920.0,
                    64.0,
                    SettingsMessage::SetDetLongSide,
                ),
                slider_row(
                    theme,
                    accent,
                    self.pending.clone(),
                    "Crosshair gap",
                    self.app_settings.ocr_tuning.crosshair_gap,
                    0.0,
                    0.1,
                    0.01,
                    SettingsMessage::SetCrosshairGap,
                ),
                switch_row::<S>(
                    theme,
                    "det_rotated",
                    "Detect rotated lines",
                    "Shared detector rotated-line switch.",
                    self.app_settings.ocr_tuning.det_rotated,
                    |s| {
                        let on = !s.settings_window().app_settings.ocr_tuning.det_rotated;
                        s.settings_window_mut()
                            .handle(SettingsMessage::SetDetRotated(on));
                    },
                ),
                switch_row::<S>(
                    theme,
                    "box_placement_cap",
                    "CTC-anchored character placement",
                    "Shared CAP placement switch for recognised character boxes.",
                    self.app_settings.ocr_tuning.box_placement_cap,
                    |s| {
                        let on = !s
                            .settings_window()
                            .app_settings
                            .ocr_tuning
                            .box_placement_cap;
                        s.settings_window_mut()
                            .handle(SettingsMessage::SetBoxPlacementCap(on));
                    },
                ),
        ];
        scroll = scroll.child(section_card(theme, "OCR Tuning", ocr_children));

        // --- Gamepad / repeat prefs ---
        let gamepad_children = vec![
            switch_row::<S>(
                theme,
                "gamepad_layout_swap",
                "Swap gamepad confirm/back",
                "Nintendo A/B layout in the shared gamepad policy.",
                self.app_settings.gamepad.layout_swap,
                |s| {
                    let on = !s.settings_window().app_settings.gamepad.layout_swap;
                    s.settings_window_mut()
                        .handle(SettingsMessage::SetGamepadLayoutSwap(on));
                },
            ),
            switch_row::<S>(
                theme,
                "gamepad_shortcut",
                "Gamepad L1+R1 shortcut",
                "Shared global-shortcut preference (Android overlay).",
                self.app_settings.gamepad.global_shortcut_enabled,
                |s| {
                    let on = !s
                        .settings_window()
                        .app_settings
                        .gamepad
                        .global_shortcut_enabled;
                    s.settings_window_mut()
                        .handle(SettingsMessage::SetGamepadGlobalShortcut(on));
                },
            ),
            slider_row(
                theme,
                accent,
                self.pending.clone(),
                "Navigation repeat delay",
                self.app_settings.gamepad.delay_ms as f32,
                100.0,
                1000.0,
                50.0,
                SettingsMessage::SetGamepadDelay,
            ),
            slider_row(
                theme,
                accent,
                self.pending.clone(),
                "Navigation repeat rate",
                self.app_settings.gamepad.rate_hz as f32,
                1.0,
                60.0,
                1.0,
                SettingsMessage::SetGamepadRate,
            ),
        ];
        scroll = scroll.child(section_card(theme, "Controls", gamepad_children));

        // --- Window capture ---
        let capture_children = vec![
            hint(
                theme,
                "Captures the focused window and looks up its Japanese text. This also authorizes KWin to pass screenshots to InstantJPDict.",
            ),
            hint(theme, &format!("Command: {}", capture::capture_command())),
            hint(
                theme,
                &match &self.capture_shortcut {
                    Some(combo) => format!("Current shortcut: {combo}"),
                    None => "Current shortcut: not registered yet".to_string(),
                },
            ),
            action_button::<S>(
                theme,
                accent,
                "Set Up Capture Shortcut",
                !self.busy,
                true,
                |s| {
                    s.settings_window_mut()
                        .handle(SettingsMessage::SetupCaptureShortcut)
                },
            ),
            action_button::<S>(
                theme,
                accent,
                "Copy Capture Command",
                !self.busy,
                false,
                |s| {
                    s.settings_window_mut()
                        .handle(SettingsMessage::CopyCaptureCommand)
                },
            ),
            action_button::<S>(
                theme,
                accent,
                "Open Keyboard Shortcuts",
                !self.busy,
                false,
                |s| {
                    s.settings_window_mut()
                        .handle(SettingsMessage::OpenCaptureShortcutSettings)
                },
            ),
            hint(
                theme,
                &format!(
                    "Registers {}, or Ctrl+Alt+S if that key is taken. To use another key, add the command above in System Settings → Keyboard → Shortcuts.",
                    capture::DEFAULT_CAPTURE_SHORTCUT
                ),
            ),
        ];
        scroll = scroll.child(section_card(theme, "Window Capture", capture_children));

        // --- Dictionary actions / catalog / manager ---
        let mut dict_children = vec![
            action_button::<S>(
                theme,
                accent,
                "Import Yomitan Dictionary (.zip)",
                !self.busy,
                true,
                |s| {
                    s.settings_window_mut()
                        .handle(SettingsMessage::ImportDictionary)
                },
            ),
            action_button::<S>(
                theme,
                accent,
                "Refresh Dictionary List",
                !self.busy,
                false,
                |s| {
                    s.settings_window_mut()
                        .handle(SettingsMessage::RefreshStatus)
                },
            ),
            action_button::<S>(
                theme,
                accent,
                "Rebuild English Gloss Index",
                !self.busy,
                false,
                |s| {
                    s.settings_window_mut()
                        .handle(SettingsMessage::RebuildGlossIndex)
                },
            ),
        ];
        for entry in self.catalog {
            let installed = catalog::is_installed(&self.dictionaries, entry);
            dict_children.push(catalog_row::<S>(
                theme,
                accent,
                entry,
                installed,
                self.busy,
            ));
        }
        scroll = scroll.child(section_card(theme, "Dictionary Catalog", dict_children));

        let mut manager_children = Vec::new();
        if self.dictionaries.is_empty() {
            manager_children.push(hint(theme, "No dictionaries imported yet."));
        } else {
            for dict in &self.dictionaries {
                manager_children.push(dict_row::<S>(theme, dict, self.busy));
            }
        }
        scroll = scroll.child(section_card(theme, "Dictionary Manager", manager_children));

        // --- Bookmarks (shared data::bookmarks) ---
        let mut bookmark_children = vec![action_button::<S>(
            theme,
            accent,
            "Export Bookmarks (CSV)",
            !self.busy && !self.bookmarks.is_empty(),
            false,
            |s| {
                s.settings_window_mut()
                    .handle(SettingsMessage::ExportBookmarks)
            },
        )];
        if self.bookmarks.is_empty() {
            bookmark_children.push(hint(theme, "No bookmarks saved yet."));
        } else {
            for bookmark in &self.bookmarks {
                bookmark_children.push(bookmark_row::<S>(theme, bookmark, self.busy));
            }
        }
        scroll = scroll.child(section_card(theme, "Bookmarks", bookmark_children));

        content = content.child(scroll);
        content
    }

    fn progress_widgets(&self, theme: theme::Theme, accent: Color) -> Vec<El> {
        let mut out = Vec::new();
        if self.import_running {
            if let Some(ref progress) = self.import_progress {
                out.extend(import_progress_widgets(progress, theme, accent));
            }
        }
        if self.install_running {
            if let Some(InstallProgress::Download { written, total }) = &self.install_progress {
                let mb = |b: u64| b as f64 / 1_048_576.0;
                let text_value = format!(
                    "Downloading {}: {:.1} / {:.1} MB",
                    self.install_entry.as_deref().unwrap_or("dictionary"),
                    mb(*written),
                    mb(*total),
                );
                let fraction = if *total > 0 {
                    *written as f32 / *total as f32
                } else {
                    0.0
                };
                out.push(widgets::progress_bar(
                    Some(&text_value),
                    fraction,
                    &theme,
                    accent,
                ));
            }
            if let Some(InstallProgress::Import(progress)) = &self.install_progress {
                out.extend(import_progress_widgets(progress, theme, accent));
            }
        }
        out
    }
}

fn screen_text_mode_row<S: SettingsHost>(
    theme: theme::Theme,
    accent: Color,
    current: &str,
) -> El {
    let mode_button = |mode: &'static str, label: &'static str| -> El {
        let selected = current == mode;
        let mut b = el()
            .key(format!("screen-mode-{mode}"))
            .role("radio")
            .label(label)
            .checked(selected)
            .grow(1.0)
            .min_h(40.0)
            .radius(radius::FIELD)
            .fill(if selected { accent } else { theme.control_off })
            .center();
        if !selected {
            b = b
                .hover(theme.hover)
                .cursor(rune::Cursor::Pointer)
                .on_press(send::<S>(SettingsMessage::SetScreenTextMode(
                    mode.to_string(),
                )));
        }
        b.child(
            text(label)
                .font(typography::BUTTON)
                .color(if selected { theme.knob } else { theme.text }),
        )
    };
    col()
        .w_full()
        .gap(6.0)
        .padding(10.0)
        .child(
            text("Screen text source")
                .font(typography::BODY)
                .color(theme.text),
        )
        .child(
            row()
                .w_full()
                .gap(8.0)
                .child(mode_button("ocr", "OCR"))
                .child(mode_button("auto", "Auto"))
                .child(mode_button("nodes", "Nodes")),
        )
}

fn status_banner(theme: theme::Theme, body: &str) -> El {
    text(body.to_string())
        .font(typography::BODY)
        .color(theme.text)
        .padding(10.0)
        .radius(radius::FIELD)
        .fill(theme.control_off)
        .w_full()
        .wrap()
}

fn section_card(theme: theme::Theme, title: &str, children: Vec<El>) -> El {
    widgets::card_section(Some(title), &theme, children)
}

fn hint(theme: theme::Theme, body: &str) -> El {
    text(body.to_string())
        .font(typography::SECTION)
        .color(theme.text_secondary)
        .wrap()
        .w_full()
}

/// Wire a [`SettingsMessage`] to the host's window.
fn send<S: SettingsHost>(msg: SettingsMessage) -> impl Fn(&mut S) + 'static {
    move |s: &mut S| s.settings_window_mut().handle(msg.clone())
}

fn switch_row<S: SettingsHost>(
    theme: theme::Theme,
    key: &'static str,
    label: &'static str,
    subtitle: &'static str,
    on: bool,
    flip: fn(&mut S),
) -> El {
    row()
        .key(format!("{key}_row"))
        .role("checkbox")
        .label(label)
        .checked(on)
        .focusable(true)
        .w_full()
        .min_h(theme::control::ROW_MIN_HEIGHT)
        .gap(10.0)
        .items_center()
        .padding(10.0)
        .radius(radius::FIELD)
        .fill(Color::TRANSPARENT)
        .hover(theme.hover)
        .cursor(rune::Cursor::Pointer)
        .on_press(flip)
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .gap(2.0)
                .child(
                    text(label)
                        .font(typography::BODY)
                        .color(theme.text)
                        .wrap(),
                )
                .child(
                    text(subtitle)
                        .font(typography::SECTION)
                        .color(theme.text_secondary)
                        .wrap(),
                ),
        )
        .child(widgets::switch(on, &theme))
}

fn slider_row(
    theme: theme::Theme,
    accent: Color,
    pending: Rc<RefCell<Vec<SettingsMessage>>>,
    title: &str,
    value: f32,
    min: f32,
    max: f32,
    step: f32,
    make: fn(f32) -> SettingsMessage,
) -> El {
    let subtitle = format!("{value:.2}");
    let queue = pending;
    widgets::slider(
        title,
        &subtitle,
        value,
        min,
        max,
        step,
        &theme,
        accent,
        move |v| {
            queue.borrow_mut().push(make(v));
        },
    )
}

fn action_button<S: SettingsHost>(
    theme: theme::Theme,
    accent: Color,
    label: &'static str,
    enabled: bool,
    primary: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    let fill = if primary {
        if enabled {
            accent
        } else {
            theme.control_off
        }
    } else {
        theme.control_off
    };
    let mut b = el()
        .key(label)
        .role("button")
        .label(label)
        .w_full()
        .min_h(theme::control::BUTTON_MIN_HEIGHT)
        .padding(10.0)
        .radius(radius::BUTTON)
        .fill(fill)
        .center();
    if !primary {
        b = b.border(1.0, theme.card_border);
    }
    if enabled {
        b = b
            .hover(theme.hover)
            .press(theme.press)
            .cursor(rune::Cursor::Pointer)
            .on_press(on_press);
    } else {
        b = b.opacity(0.45);
    }
    b.child(
        text(label)
            .font(typography::BUTTON)
            .color(if !enabled {
                theme.text_secondary
            } else if primary {
                theme.knob
            } else {
                theme.text
            }),
    )
}

/// One catalog row: name, description + size + licence, and either an
/// Install button or the "Installed" chip.
fn catalog_row<S: SettingsHost>(
    theme: theme::Theme,
    accent: Color,
    entry: &CatalogEntry,
    installed: bool,
    disabled: bool,
) -> El {
    let info = col()
        .gap(2.0)
        .grow(1.0)
        .min_w(0.0)
        .child(
            text(entry.name.clone())
                .font(typography::BODY)
                .color(theme.text)
                .wrap()
                .w_full(),
        )
        .child(
            text(entry.description.clone())
                .font(typography::SECTION)
                .color(theme.text_secondary)
                .wrap()
                .w_full(),
        )
        .child(
            text(format!(
                "{:.1} MB, {}",
                entry.bytes as f64 / 1_048_576.0,
                entry.license
            ))
            .font(typography::SECTION)
            .color(theme.text_secondary)
            .wrap()
            .w_full(),
        );

    let action = if installed {
        widgets::chip("Installed", false, &theme, accent)
    } else {
        let id = entry.id.clone();
        let mut b = el()
            .key(format!("install-{}", entry.id))
            .role("button")
            .label("Install")
            .padding(10.0)
            .radius(radius::BUTTON)
            .fill(if disabled { theme.control_off } else { accent });
        if !disabled {
            b = b
                .hover(theme.hover)
                .cursor(rune::Cursor::Pointer)
                .on_press(send::<S>(SettingsMessage::InstallCatalog(id)));
        }
        b.child(
            text("Install")
                .font(typography::BUTTON)
                .color(if disabled { theme.text_secondary } else { theme.knob }),
        )
    };

    el().w_full()
        .padding(10.0)
        .radius(radius::FIELD)
        .fill(theme.bg)
        .border(1.0, theme.card_border)
        .child(
            row()
                .w_full()
                .gap(10.0)
                .center_y()
                .child(info)
                .child(action),
        )
}

fn dict_row<S: SettingsHost>(
    theme: theme::Theme,
    dict: &DictionaryMeta,
    disabled: bool,
) -> El {
    let name_text = if dict.built_in {
        format!("{} (bundled)", dict.name)
    } else if dict.enabled {
        dict.name.clone()
    } else {
        format!("{} (disabled)", dict.name)
    };
    let id = dict.id;
    let enabled = dict.enabled;

    let toggle = el()
        .key(format!("dict-toggle-{id}"))
        .role("checkbox")
        .label(name_text.clone())
        .checked(enabled)
        .focusable(true)
        .size(theme::control::SWITCH_WIDTH, theme::control::SWITCH_HEIGHT)
        .cursor(rune::Cursor::Pointer)
        .on_press(send::<S>(SettingsMessage::ToggleEnabled(id, !enabled)))
        .child(widgets::switch(enabled, &theme));

    let up_btn = small_button::<S>(
        theme,
        "Move up",
        "▲",
        !disabled,
        send::<S>(SettingsMessage::MoveUp(id)),
    );
    let down_btn = small_button::<S>(
        theme,
        "Move down",
        "▼",
        !disabled,
        send::<S>(SettingsMessage::MoveDown(id)),
    );

    let mut controls = row().gap(6.0).center_y().child(up_btn).child(down_btn);
    if !dict.built_in {
        controls = controls.child(text_button::<S>(
            theme,
            "Delete",
            !disabled,
            send::<S>(SettingsMessage::DeleteDictionary(id)),
        ));
    }

    el().w_full()
        .padding(10.0)
        .radius(radius::FIELD)
        .fill(theme.bg)
        .border(1.0, theme.card_border)
        .child(
            row()
                .w_full()
                .gap(10.0)
                .center_y()
                .child(toggle)
                .child(
                    el().grow(1.0).min_w(0.0).child(
                        text(name_text)
                            .font(typography::BODY)
                            .color(if dict.enabled || dict.built_in {
                                theme.text
                            } else {
                                theme.text_secondary
                            })
                            .wrap()
                            .w_full(),
                    ),
                )
                .child(controls),
        )
}

fn bookmark_row<S: SettingsHost>(
    theme: theme::Theme,
    bookmark: &Bookmark,
    disabled: bool,
) -> El {
    let title = format!(
        "{}　{}",
        bookmark.kanji,
        bookmark.reading
    );
    let subtitle = format!(
        "{} — {}",
        bookmark.dictionary_name,
        bookmark.definitions_text
    );
    let key = bookmark.key();
    row()
        .key(format!(
            "bookmark-row-{}-{}-{}",
            bookmark.kanji, bookmark.reading, bookmark.dictionary_name
        ))
        .w_full()
        .gap(10.0)
        .items_center()
        .padding(8.0)
        .radius(radius::FIELD)
        .fill(theme.bg)
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .gap(2.0)
                .child(
                    text(title)
                        .font(typography::BODY)
                        .color(theme.text)
                        .wrap()
                        .w_full(),
                )
                .child(
                    text(subtitle)
                        .font(typography::SECTION)
                        .color(theme.text_secondary)
                        .wrap()
                        .w_full(),
                ),
        )
        .child(text_button::<S>(
            theme,
            "Remove",
            !disabled,
            send::<S>(SettingsMessage::RemoveBookmark(key)),
        ))
}

fn small_button<S: SettingsHost>(
    theme: theme::Theme,
    label: &'static str,
    glyph: &'static str,
    enabled: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    let mut b = el()
        .role("button")
        .label(label)
        .size(32.0, 28.0)
        .radius(radius::CHIP_ALT)
        .fill(theme.control_off)
        .center();
    if enabled {
        b = b
            .hover(theme.hover)
            .cursor(rune::Cursor::Pointer)
            .on_press(on_press);
    } else {
        b = b.opacity(0.45);
    }
    b.child(
        text(glyph)
            .font(typography::BUTTON)
            .color(theme.text),
    )
}

fn text_button<S: SettingsHost>(
    theme: theme::Theme,
    label: &'static str,
    enabled: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    let mut b = el()
        .role("button")
        .label(label)
        .px(10.0)
        .py(6.0)
        .radius(radius::CHIP_ALT)
        .fill(theme.control_off);
    if enabled {
        b = b
            .hover(theme.hover)
            .cursor(rune::Cursor::Pointer)
            .on_press(on_press);
    } else {
        b = b.opacity(0.45);
    }
    b.child(
        text(label)
            .font(typography::SECTION)
            .color(if label == "Delete" || label == "Remove" {
                theme::error_color()
            } else {
                theme.text
            }),
    )
}

fn import_progress_widgets(progress: &ImportProgress, theme: theme::Theme, accent: Color) -> Vec<El> {
    let mut out = Vec::new();
    let percentage = if progress.banks_total > 0 {
        progress.banks_done as f32 / progress.banks_total as f32
    } else {
        0.0
    };
    let progress_text = if progress.banks_total > 0 {
        format!(
            "Importing: {} entries ({} / {} banks, {:.0}%)",
            group_digits(progress.entries_imported),
            progress.banks_done,
            progress.banks_total,
            percentage * 100.0
        )
    } else {
        format!(
            "Importing: {} entries",
            group_digits(progress.entries_imported)
        )
    };
    out.push(widgets::progress_bar(
        Some(&progress_text),
        percentage,
        &theme,
        accent,
    ));
    let sentinel =
        progress.current_file.starts_with("DONE:") || progress.current_file.starts_with("ERROR:");
    if !progress.current_file.is_empty() && !sentinel {
        let file_name = std::path::Path::new(&progress.current_file)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&progress.current_file);
        out.push(hint(theme, &format!("  → {file_name}")));
    }
    out
}

/// Unique temporary path for a catalog download (no fixed per-entry temp file).
fn unique_download_path(entry_id: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "ijd-catalog-{}-{}-{}-{}.zip",
        entry_id,
        std::process::id(),
        seq,
        nanos
    ))
}

/// `571073` → `571,073`, for entry and dictionary counts.
fn group_digits(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Put text on the Wayland/X11 clipboard. Returns an error string when none of
/// the usual tools is available, so the caller can show the command instead.
pub(crate) fn copy_to_clipboard(text: &str) -> Result<(), String> {
    let tools: [(&str, &[&str]); 3] = [
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["--clipboard", "--input"]),
    ];
    for (tool, args) in tools {
        let child = Command::new(tool)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        let Ok(mut child) = child else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        match child.wait() {
            Ok(status) if status.success() => return Ok(()),
            _ => continue,
        }
    }
    Err("no clipboard tool (wl-copy, xclip, or xsel) found".to_string())
}

/// Open the Plasma keyboard-shortcuts KCM. The command was copied to the
/// clipboard just before this, so the user only has to add a command entry and
/// paste.
fn open_capture_shortcut_settings() -> Result<(), String> {
    let openers: [(&str, &[&str]); 3] = [
        ("kcmshell6", &["kcm_keys"]),
        ("systemsettings", &["kcm_keys"]),
        ("systemsettings5", &["kcm_keys"]),
    ];
    for (program, args) in openers {
        match Command::new(program)
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(_) => return Ok(()),
            Err(_) => continue,
        }
    }
    Err("neither kcmshell6 nor systemsettings is available".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_db() -> Arc<DictionaryDatabase> {
        Arc::new(DictionaryDatabase::open(":memory:").expect("in-memory db"))
    }

    #[test]
    fn pitch_message_updates_snapshot_copy() {
        let mut window = SettingsWindow::new(empty_db(), AppSettings::default());
        assert!(!window.app_settings.pitch_accent);
        window.handle(SettingsMessage::SetPitchAccent(true));
        assert!(window.app_settings.pitch_accent);
        window.handle(SettingsMessage::SetPitchAccent(false));
        assert!(!window.app_settings.pitch_accent);
    }

    #[test]
    fn new_settings_messages_update_shared_schema_fields() {
        let mut window = SettingsWindow::new(empty_db(), AppSettings::default());
        window.handle(SettingsMessage::SetShowDiffButton(true));
        window.handle(SettingsMessage::SetDoubleTapZoom(true));
        window.handle(SettingsMessage::SetBlankGaps(false));
        window.handle(SettingsMessage::SetOverlayScreenshotAlpha(0.9));
        window.handle(SettingsMessage::SetDetThresh(0.42));
        window.handle(SettingsMessage::SetDetUnclip(1.25));
        window.handle(SettingsMessage::SetXOvelap(0.33));
        window.handle(SettingsMessage::SetRecSquish(0.75));
        window.handle(SettingsMessage::SetDetRotated(false));
        window.handle(SettingsMessage::SetBoxPlacementCap(false));
        window.handle(SettingsMessage::SetDetLongSide(1280.4));
        window.handle(SettingsMessage::SetCrosshairGap(0.04));
        window.handle(SettingsMessage::SetGamepadLayoutSwap(true));
        window.handle(SettingsMessage::SetGamepadGlobalShortcut(true));
        window.handle(SettingsMessage::SetGamepadDelay(250.2));
        window.handle(SettingsMessage::SetGamepadRate(30.1));
        let s = &window.app_settings;
        assert!(s.show_overlay_diff_button);
        assert!(s.double_tap_zoom);
        assert!(!s.blank_gaps);
        assert!((s.overlay_screenshot_alpha - 0.9).abs() < 1e-6);
        assert!((s.ocr_tuning.det_thresh - 0.42).abs() < 1e-6);
        assert!((s.ocr_tuning.det_unclip - 1.25).abs() < 1e-6);
        assert!((s.ocr_tuning.x_overlap - 0.33).abs() < 1e-6);
        assert!((s.ocr_tuning.rec_squish - 0.75).abs() < 1e-6);
        assert!(!s.ocr_tuning.det_rotated);
        assert!(!s.ocr_tuning.box_placement_cap);
        assert_eq!(s.ocr_tuning.det_long_side, 1280);
        assert!((s.ocr_tuning.crosshair_gap - 0.04).abs() < 1e-6);
        assert!(s.gamepad.layout_swap);
        assert!(s.gamepad.global_shortcut_enabled);
        assert_eq!(s.gamepad.delay_ms, 250);
        assert_eq!(s.gamepad.rate_hz, 30);
    }

    #[test]
    fn bookmark_list_and_remove_use_shared_store() {
        let db = empty_db();
        let candidate = jpdict_core::models::BookmarkCandidate {
            kanji: "食べる".into(),
            reading: "たべる".into(),
            dictionary_name: "TestDict".into(),
            definitions_text: "to eat".into(),
        };
        bookmarks::toggle_bookmark(&db, &candidate).unwrap();
        let mut window = SettingsWindow::new(Arc::clone(&db), AppSettings::default());
        assert_eq!(window.bookmarks.len(), 1);
        let csv = bookmarks::export_bookmarks_csv(&db, true).unwrap();
        assert!(csv.contains("食べる"));
        let key = candidate.key();
        window.handle(SettingsMessage::RemoveBookmark(key));
        assert!(window.bookmarks.is_empty());
        assert!(bookmarks::list_bookmarks(&db).unwrap().is_empty());
    }

    #[test]
    fn catalog_download_paths_are_unique() {
        let a = unique_download_path("jitendex");
        let b = unique_download_path("jitendex");
        assert_ne!(a, b);
        assert!(a.file_name().unwrap().to_string_lossy().starts_with("ijd-catalog-jitendex-"));
    }


    struct DummyHost {
        window: SettingsWindow,
    }

    impl SettingsHost for DummyHost {
        fn settings_window(&self) -> &SettingsWindow {
            &self.window
        }
        fn settings_window_mut(&mut self) -> &mut SettingsWindow {
            &mut self.window
        }
        fn finish_wizard(&mut self) {}
    }

    fn settings_screen(s: &DummyHost, _cx: &mut rune::Cx<DummyHost>) -> El {
        s.window.view::<DummyHost>()
    }

    #[test]
    fn settings_view_renders_with_shared_components() {
        let window = SettingsWindow::new(empty_db(), AppSettings::default());
        let host = DummyHost { window };
        let mut rt = rune::Runtime::new(
            host,
            settings_screen,
            (760.0, 1000.0),
            rune::Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.find("furigana_row").is_some());
        assert!(rt.find("diff_button_row").is_some());
        assert!(rt.find("screen-mode-ocr").is_some());
        assert!(rt.find("gamepad_layout_swap_row").is_some());
        rt.click("furigana_row");
        assert!(rt.state.window.app_settings().furigana_filter);
    }

    #[test]
    fn ocr_tuning_gloss_rebuild_reports_status() {
        let db = empty_db();
        let mut window = SettingsWindow::new(db, AppSettings::default());
        window.handle(SettingsMessage::RebuildGlossIndex);
        assert!(window.status_text.contains("Rebuilt"));
    }
}
