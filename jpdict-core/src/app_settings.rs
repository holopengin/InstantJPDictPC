//! Shared JSON settings store.
//!
//! The file sits next to `dictionary.sqlite` in the platform's data directory
//! (mobile: `filesDir/settings.json`; desktop: the `ProjectDirs` data dir).
//! `AppSettings` is deliberately a flat, `#[serde(default)]` struct: a missing
//! key reads as its default, an unknown face string normalizes to sans (see
//! [`FontFace`]), and unknown keys written by a newer build are ignored — a
//! partial or stale file never fails the whole load.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::overlay_font::FontFace;

/// File name inside the app data directory.
pub const SETTINGS_FILE: &str = "settings.json";

/// Default screen-text capture mode (always OCR; tree modes are experimental).
pub const DEFAULT_SCREEN_TEXT_MODE: &str = "ocr";
/// Default manual lookup direction (Japanese → English).
pub const DEFAULT_MANUAL_LOOKUP_MODE: &str = "jp_to_en";

/// OCR pipeline tunables (ported from mobile `OcrEngine` / debug settings).
/// Defaults are the shipped mobile values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OcrTuning {
    /// PPOCR detection threshold (mobile `ppocr_det_thresh`).
    pub det_thresh: f32,
    /// Detection unclip ratio (`ppocr_det_unclip_ratio`).
    pub det_unclip: f32,
    /// X overlap threshold between detected boxes (`x_overlap_thresh`).
    pub x_overlap: f32,
    /// Recognition squish factor (`rec_squish_factor`).
    pub rec_squish: f32,
    /// Rotated-line detection switch (`ppocr_det_rotated`), on by default.
    pub det_rotated: bool,
    /// CTC-anchored char placement switch (`box_placement_cap`).
    pub box_placement_cap: bool,
    /// Detector long side in pixels (`det_long_side`).
    pub det_long_side: i32,
    /// Crosshair gap fraction (`crosshair_gap`).
    pub crosshair_gap: f32,
}

impl Default for OcrTuning {
    fn default() -> Self {
        Self {
            det_thresh: 0.25,
            det_unclip: 0.70,
            x_overlap: 0.40,
            rec_squish: 0.5,
            det_rotated: true,
            box_placement_cap: true,
            det_long_side: 960,
            crosshair_gap: 0.02,
        }
    }
}

/// Gamepad/keyboard-repeat preferences (mobile `gamepad_prefs` folded into
/// the shared settings schema).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GamepadSettings {
    /// Swap A/B (Nintendo layout) vs A/B (Xbox layout).
    pub layout_swap: bool,
    /// L1+R1 global shortcut to open the overlay.
    pub global_shortcut_enabled: bool,
    /// Hold-to-repeat delay in milliseconds (100..1000).
    pub delay_ms: i32,
    /// Hold-to-repeat rate in repeats per second (1..60).
    pub rate_hz: i32,
}

impl Default for GamepadSettings {
    fn default() -> Self {
        Self {
            layout_swap: false,
            global_shortcut_enabled: false,
            delay_ms: 500,
            rate_hz: 20,
        }
    }
}

impl GamepadSettings {
    /// Repeat interval in milliseconds: `max(16, 1000/rate)`.
    pub fn repeat_interval_ms(&self) -> u64 {
        let rate = self.rate_hz.clamp(1, 60) as u64;
        (1000 / rate).max(16)
    }
}

/// Everything the frontend can persist. Extend by adding a field with a
/// `Default`; older files keep loading.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    /// Face the OCR overlay paints in — and, on desktop, the Rune dictionary
    /// panel too.
    pub overlay_font: FontFace,
    /// Furigana filtering for screenshots/captures (off by default; the rule
    /// is flaky on camera photos and a wrong drop costs a whole line).
    pub furigana_filter: bool,
    /// Separate furigana filter switch for camera mode.
    pub furigana_filter_camera: bool,
    /// Display pitch accent line under dictionary entries (off by default).
    pub pitch_accent: bool,
    /// Whether the first-run wizard has been shown and dismissed.
    pub first_run_complete: bool,
    /// Experimental OCR diff button in the overlay (off by default).
    pub show_overlay_diff_button: bool,
    /// Double-tap zoom is opt-in (off by default; it adds a close delay).
    pub double_tap_zoom: bool,
    /// Clickable blanks where a vertical line looks like it dropped a char
    /// (on by default).
    pub blank_gaps: bool,
    /// Screenshot translucency alpha (mobile default 0.7).
    pub overlay_screenshot_alpha: f32,
    /// Capture text source: `ocr` (default), `auto`, or `nodes`.
    pub screen_text_mode: String,
    /// Manual lookup direction: `jp_to_en` (default) or `en_to_jp`.
    pub manual_lookup_mode: String,
    /// OCR tuning parameters.
    pub ocr_tuning: OcrTuning,
    /// Gamepad and key-repeat preferences.
    pub gamepad: GamepadSettings,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            overlay_font: FontFace::Sans,
            furigana_filter: false,
            furigana_filter_camera: false,
            pitch_accent: false,
            first_run_complete: false,
            show_overlay_diff_button: false,
            double_tap_zoom: false,
            blank_gaps: true,
            overlay_screenshot_alpha: 0.7,
            screen_text_mode: DEFAULT_SCREEN_TEXT_MODE.to_string(),
            manual_lookup_mode: DEFAULT_MANUAL_LOOKUP_MODE.to_string(),
            ocr_tuning: OcrTuning::default(),
            gamepad: GamepadSettings::default(),
        }
    }
}

impl AppSettings {
    /// Read the store. A missing file is normal (first run) and yields the
    /// defaults; an unreadable or malformed file warns and does the same, so
    /// a bad settings file can never take the app down.
    pub fn load(data_dir: &Path) -> Self {
        let path = data_dir.join(SETTINGS_FILE);
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Self::default(),
            Err(e) => {
                eprintln!(
                    "[settings] cannot read {}: {e}; using defaults",
                    path.display()
                );
                return Self::default();
            }
        };
        match serde_json::from_str(&text) {
            Ok(settings) => settings,
            Err(e) => {
                eprintln!(
                    "[settings] {} is not valid JSON ({e}); using defaults",
                    path.display()
                );
                Self::default()
            }
        }
    }

    /// Write the store. Temp file + rename: a crash mid-write cannot leave a
    /// half-written settings file behind.
    pub fn save(&self, data_dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(data_dir)?;
        let path = data_dir.join(SETTINGS_FILE);
        let tmp = data_dir.join(format!("{SETTINGS_FILE}.tmp"));
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, &path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A fresh temp dir; the `--test-threads=1` run makes the name unique.
    fn sandbox(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ijd_settings_test_{}_{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// No file yet: defaults, with sans as the shipped face and mobile values.
    #[test]
    fn missing_file_reads_defaults() {
        let dir = sandbox("missing");
        let settings = AppSettings::load(&dir);
        assert_eq!(settings, AppSettings::default());
        assert_eq!(settings.overlay_font, FontFace::Sans);
        assert!(!settings.furigana_filter, "the furigana rule ships off");
        assert!(!settings.furigana_filter_camera);
        assert!(!settings.pitch_accent, "the pitch line ships off");
        assert!(!settings.first_run_complete, "a fresh install sees the wizard");
        assert!(!settings.show_overlay_diff_button);
        assert!(!settings.double_tap_zoom);
        assert!(settings.blank_gaps, "clickable blanks ship on");
        assert_eq!(settings.overlay_screenshot_alpha, 0.7);
        assert_eq!(settings.screen_text_mode, "ocr");
        assert_eq!(settings.manual_lookup_mode, "jp_to_en");

        assert_eq!(settings.ocr_tuning, OcrTuning::default());
        assert_eq!(settings.ocr_tuning.det_thresh, 0.25);
        assert_eq!(settings.ocr_tuning.det_unclip, 0.70);
        assert_eq!(settings.ocr_tuning.x_overlap, 0.40);
        assert_eq!(settings.ocr_tuning.rec_squish, 0.5);
        assert!(settings.ocr_tuning.det_rotated);
        assert!(settings.ocr_tuning.box_placement_cap);
        assert_eq!(settings.ocr_tuning.det_long_side, 960);
        assert_eq!(settings.ocr_tuning.crosshair_gap, 0.02);

        assert_eq!(settings.gamepad, GamepadSettings::default());
        assert!(!settings.gamepad.layout_swap);
        assert!(!settings.gamepad.global_shortcut_enabled);
        assert_eq!(settings.gamepad.delay_ms, 500);
        assert_eq!(settings.gamepad.rate_hz, 20);
        assert_eq!(settings.gamepad.repeat_interval_ms(), 50);
        assert_eq!(
            GamepadSettings {
                rate_hz: 0,
                ..GamepadSettings::default()
            }
            .repeat_interval_ms(),
            1000
        );
        assert_eq!(
            GamepadSettings {
                rate_hz: 1000,
                ..GamepadSettings::default()
            }
            .repeat_interval_ms(),
            16
        );
    }

    /// #100: the furigana switch round-trips through the store.
    #[test]
    fn furigana_filter_round_trips() {
        let dir = sandbox("furigana");
        let on = AppSettings {
            furigana_filter: true,
            furigana_filter_camera: true,
            ..AppSettings::default()
        };
        on.save(&dir).expect("save on");
        let loaded = AppSettings::load(&dir);
        assert!(loaded.furigana_filter);
        assert!(loaded.furigana_filter_camera);

        let off = AppSettings {
            furigana_filter: false,
            furigana_filter_camera: false,
            ..AppSettings::default()
        };
        off.save(&dir).expect("save off");
        let loaded = AppSettings::load(&dir);
        assert!(!loaded.furigana_filter);
        assert!(!loaded.furigana_filter_camera);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #43/#86: the pitch switch round-trips through the store.
    #[test]
    fn pitch_accent_round_trips() {
        let dir = sandbox("pitch");
        let on = AppSettings {
            pitch_accent: true,
            ..AppSettings::default()
        };
        on.save(&dir).expect("save on");
        assert!(AppSettings::load(&dir).pitch_accent);

        let off = AppSettings {
            pitch_accent: false,
            ..AppSettings::default()
        };
        off.save(&dir).expect("save off");
        assert!(!AppSettings::load(&dir).pitch_accent);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The first-run flag round-trips and defaults to false.
    #[test]
    fn first_run_flag_round_trips() {
        let dir = sandbox("first_run");
        let done = AppSettings {
            first_run_complete: true,
            ..AppSettings::default()
        };
        done.save(&dir).expect("save done");
        assert!(AppSettings::load(&dir).first_run_complete);

        let fresh = AppSettings {
            first_run_complete: false,
            ..AppSettings::default()
        };
        fresh.save(&dir).expect("save fresh");
        assert!(!AppSettings::load(&dir).first_run_complete);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Selecting serif survives a save/load cycle, and switching back does too.
    #[test]
    fn round_trip_persists_the_face() {
        let dir = sandbox("round_trip");
        let serif = AppSettings {
            overlay_font: FontFace::Serif,
            ..AppSettings::default()
        };
        serif.save(&dir).expect("save serif");
        assert_eq!(AppSettings::load(&dir), serif);
        assert!(std::fs::read_to_string(dir.join(SETTINGS_FILE))
            .unwrap()
            .contains("\"serif\""));

        let sans = AppSettings {
            overlay_font: FontFace::Sans,
            ..AppSettings::default()
        };
        sans.save(&dir).expect("save sans");
        assert_eq!(AppSettings::load(&dir).overlay_font, FontFace::Sans);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_extended_setting_round_trips() {
        let dir = sandbox("extended");
        let settings = AppSettings {
            overlay_font: FontFace::Serif,
            furigana_filter: true,
            furigana_filter_camera: true,
            pitch_accent: true,
            first_run_complete: true,
            show_overlay_diff_button: true,
            double_tap_zoom: true,
            blank_gaps: false,
            overlay_screenshot_alpha: 0.85,
            screen_text_mode: "auto".into(),
            manual_lookup_mode: "en_to_jp".into(),
            ocr_tuning: OcrTuning {
                det_thresh: 0.4,
                det_unclip: 1.2,
                x_overlap: 0.3,
                rec_squish: 0.7,
                det_rotated: false,
                box_placement_cap: false,
                det_long_side: 1280,
                crosshair_gap: 0.05,
            },
            gamepad: GamepadSettings {
                layout_swap: true,
                global_shortcut_enabled: true,
                delay_ms: 250,
                rate_hz: 30,
            },
        };
        settings.save(&dir).expect("save");
        assert_eq!(AppSettings::load(&dir), settings);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A missing key and an unknown face value both read as the default, and
    /// keys from a future build are ignored rather than failing the load.
    #[test]
    fn missing_and_unknown_keys_read_defaults() {
        let dir = sandbox("keys");
        std::fs::create_dir_all(&dir).unwrap();

        std::fs::write(dir.join(SETTINGS_FILE), "{}").unwrap();
        assert_eq!(AppSettings::load(&dir), AppSettings::default());

        // An old file without the newer keys reads their defaults.
        std::fs::write(
            dir.join(SETTINGS_FILE),
            r#"{"overlay_font":"sans","furigana_filter":true}"#,
        )
        .unwrap();
        let loaded = AppSettings::load(&dir);
        assert!(loaded.furigana_filter);
        assert!(!loaded.furigana_filter_camera);
        assert!(!loaded.pitch_accent, "missing pitch key reads as off");
        assert!(!loaded.first_run_complete, "missing wizard key reads as not complete");
        assert!(loaded.blank_gaps, "missing blank-gaps key reads as on");
        assert_eq!(loaded.overlay_screenshot_alpha, 0.7);
        assert_eq!(loaded.screen_text_mode, "ocr");
        assert_eq!(loaded.manual_lookup_mode, "jp_to_en");
        assert_eq!(loaded.ocr_tuning, OcrTuning::default());
        assert_eq!(loaded.gamepad, GamepadSettings::default());

        // Unknown values/keys and partial nested objects degrade gracefully.
        std::fs::write(
            dir.join(SETTINGS_FILE),
            r#"{
                "overlay_font":"comic",
                "future_option":1,
                "ocr_tuning":{"det_thresh":0.4,"future_tuning_key":true},
                "gamepad":{"layout_swap":true,"future_gamepad_key":9}
            }"#,
        )
        .unwrap();
        let loaded = AppSettings::load(&dir);
        assert_eq!(loaded.overlay_font, FontFace::Sans);
        assert_eq!(loaded.ocr_tuning.det_thresh, 0.4);
        assert_eq!(loaded.ocr_tuning.det_unclip, 0.70);
        assert!(loaded.ocr_tuning.det_rotated);
        assert!(loaded.gamepad.layout_swap);
        assert_eq!(loaded.gamepad.delay_ms, 500);
        assert_eq!(loaded.gamepad.rate_hz, 20);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A corrupt file degrades to defaults instead of an error.
    #[test]
    fn corrupt_file_reads_defaults() {
        let dir = sandbox("corrupt");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(SETTINGS_FILE), "{not json").unwrap();
        assert_eq!(AppSettings::load(&dir), AppSettings::default());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The temp file must not linger after a successful save.
    #[test]
    fn save_leaves_no_temp_file() {
        let dir = sandbox("temp");
        AppSettings::default().save(&dir).expect("save");
        assert!(!dir.join(format!("{SETTINGS_FILE}.tmp")).exists());
        assert!(dir.join(SETTINGS_FILE).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
