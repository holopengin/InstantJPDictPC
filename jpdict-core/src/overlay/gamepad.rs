//! Abstract controller policy shared by both apps.
//!
//! Platform keycodes stay in the host: Android maps `KeyEvent.keyCode` to
//! [`GamepadKey`] (or passes the Android constant name to
//! [`resolve_gamepad_action_name`]); the PC maps its own keys. What is shared
//! is the action mapping, layout-swap policy, navigation axis swap and the
//! hold-to-repeat interval (`max(16, 1000 / rate)`).

use serde::{Deserialize, Serialize};

use crate::models::GamepadAction;

/// Abstract controller/key vocabulary (the Android key set the app handles).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GamepadKey {
    DpadLeft,
    DpadRight,
    DpadUp,
    DpadDown,
    Enter,
    DpadCenter,
    Escape,
    Back,
    ButtonA,
    ButtonB,
    L1,
    L2,
    R1,
    R2,
}

impl GamepadKey {
    /// Parse an Android `KeyEvent.KEYCODE_*` constant name, its short form, or
    /// a snake/camel-case name. Unknown names return `None`.
    pub fn parse(name: &str) -> Option<Self> {
        let normalised: String = name
            .trim()
            .trim_start_matches("KEYCODE_")
            .chars()
            .filter(|c| *c != '_' && *c != '-' && *c != ' ')
            .flat_map(|c| c.to_lowercase())
            .collect();
        match normalised.as_str() {
            "dpadleft" | "left" => Some(Self::DpadLeft),
            "dpadright" | "right" => Some(Self::DpadRight),
            "dpadup" | "up" => Some(Self::DpadUp),
            "dpaddown" | "down" => Some(Self::DpadDown),
            "enter" => Some(Self::Enter),
            "dpadcenter" | "center" => Some(Self::DpadCenter),
            "escape" | "esc" => Some(Self::Escape),
            "back" => Some(Self::Back),
            "buttona" | "a" => Some(Self::ButtonA),
            "buttonb" | "b" => Some(Self::ButtonB),
            "l1" | "buttonl1" => Some(Self::L1),
            "l2" | "buttonl2" => Some(Self::L2),
            "r1" | "buttonr1" => Some(Self::R1),
            "r2" | "buttonr2" => Some(Self::R2),
            _ => None,
        }
    }
}

/// Port of `OcrOverlayStateController.resolveGamepadAction`. `None` is the
/// mobile `GamepadAction.NONE` case.
pub fn resolve_gamepad_action(key: GamepadKey, layout_swap: bool) -> Option<GamepadAction> {
    let confirm_on_a = !layout_swap;
    match key {
        GamepadKey::DpadLeft => Some(GamepadAction::NavigateLeft),
        GamepadKey::DpadRight => Some(GamepadAction::NavigateRight),
        GamepadKey::DpadUp => Some(GamepadAction::NavigateUp),
        GamepadKey::DpadDown => Some(GamepadAction::NavigateDown),
        GamepadKey::Enter | GamepadKey::DpadCenter => Some(GamepadAction::Confirm),
        GamepadKey::ButtonA => Some(if confirm_on_a {
            GamepadAction::Confirm
        } else {
            GamepadAction::Back
        }),
        GamepadKey::ButtonB => Some(if confirm_on_a {
            GamepadAction::Back
        } else {
            GamepadAction::Confirm
        }),
        GamepadKey::Back | GamepadKey::Escape => Some(GamepadAction::Back),
        GamepadKey::L1 | GamepadKey::L2 => Some(GamepadAction::ScrollUp),
        GamepadKey::R1 | GamepadKey::R2 => Some(GamepadAction::ScrollDown),
    }
}

/// Resolve a platform key name (e.g. `"KEYCODE_BUTTON_A"`) with the layout
/// swap preference.
pub fn resolve_gamepad_action_name(name: &str, layout_swap: bool) -> Option<GamepadAction> {
    resolve_gamepad_action(GamepadKey::parse(name)?, layout_swap)
}

/// True when the key maps to an action under either layout-swap value
/// (mobile `isHandledKey`).
pub fn is_handled_key_name(name: &str) -> bool {
    let Some(key) = GamepadKey::parse(name) else {
        return false;
    };
    resolve_gamepad_action(key, false).is_some() || resolve_gamepad_action(key, true).is_some()
}

/// Hold-to-repeat interval in milliseconds: `max(16, 1000 / rate)`. The rate is
/// clamped to `1..=60` like the persisted settings schema (default 20 Hz ->
/// 50 ms).
pub fn repeat_interval_ms(rate_hz: i32) -> u64 {
    let rate = rate_hz.clamp(1, 60) as u64;
    (1000 / rate).max(16)
}

/// Navigation direction index for `NavGraph` (0=N, 1=S, 2=E, 3=W).
pub fn navigate_direction(action: GamepadAction) -> Option<usize> {
    match action {
        GamepadAction::NavigateUp => Some(0),
        GamepadAction::NavigateDown => Some(1),
        GamepadAction::NavigateRight => Some(2),
        GamepadAction::NavigateLeft => Some(3),
        _ => None,
    }
}

/// Alternatives-grid navigation delta (port of `navigateAlternatives`): in
/// landscape the vertical axis steps the grid, in portrait the horizontal
/// axis does. `0` means the direction is not on the active axis.
pub fn alternatives_delta(action: GamepadAction, landscape: bool) -> i32 {
    match (action, landscape) {
        (GamepadAction::NavigateDown, true) | (GamepadAction::NavigateRight, false) => 1,
        (GamepadAction::NavigateUp, true) | (GamepadAction::NavigateLeft, false) => -1,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dpad_maps_to_navigation_and_scroll_buttons_to_scroll() {
        assert_eq!(
            resolve_gamepad_action(GamepadKey::DpadLeft, false),
            Some(GamepadAction::NavigateLeft)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::DpadRight, false),
            Some(GamepadAction::NavigateRight)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::DpadUp, false),
            Some(GamepadAction::NavigateUp)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::DpadDown, false),
            Some(GamepadAction::NavigateDown)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::L1, false),
            Some(GamepadAction::ScrollUp)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::L2, false),
            Some(GamepadAction::ScrollUp)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::R1, false),
            Some(GamepadAction::ScrollDown)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::R2, false),
            Some(GamepadAction::ScrollDown)
        );
    }

    #[test]
    fn confirm_and_back_swap_a_and_b_with_layout_swap() {
        assert_eq!(
            resolve_gamepad_action(GamepadKey::ButtonA, false),
            Some(GamepadAction::Confirm)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::ButtonB, false),
            Some(GamepadAction::Back)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::ButtonA, true),
            Some(GamepadAction::Back)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::ButtonB, true),
            Some(GamepadAction::Confirm)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::Enter, false),
            Some(GamepadAction::Confirm)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::Enter, true),
            Some(GamepadAction::Confirm)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::DpadCenter, true),
            Some(GamepadAction::Confirm)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::Back, false),
            Some(GamepadAction::Back)
        );
        assert_eq!(
            resolve_gamepad_action(GamepadKey::Escape, true),
            Some(GamepadAction::Back)
        );
    }

    #[test]
    fn android_constant_names_parse_and_unknown_keys_do_not() {
        assert_eq!(
            resolve_gamepad_action_name("KEYCODE_BUTTON_A", false),
            Some(GamepadAction::Confirm)
        );
        assert_eq!(
            resolve_gamepad_action_name("KEYCODE_BUTTON_B", false),
            Some(GamepadAction::Back)
        );
        assert_eq!(
            resolve_gamepad_action_name("KEYCODE_BUTTON_L1", true),
            Some(GamepadAction::ScrollUp)
        );
        assert_eq!(
            resolve_gamepad_action_name("KEYCODE_BUTTON_R2", false),
            Some(GamepadAction::ScrollDown)
        );
        assert_eq!(resolve_gamepad_action_name("KEYCODE_HOME", false), None);
        assert!(!is_handled_key_name("nonsense"));
        assert!(is_handled_key_name("KEYCODE_BUTTON_A"));
    }

    #[test]
    fn repeat_interval_is_at_least_16ms_and_matches_the_default_rate() {
        assert_eq!(repeat_interval_ms(20), 50);
        assert_eq!(repeat_interval_ms(1000), 16);
        assert_eq!(repeat_interval_ms(0), 1000);
        assert_eq!(repeat_interval_ms(1), 1000);
    }

    #[test]
    fn alternatives_navigation_axis_swaps_between_portrait_and_landscape() {
        assert_eq!(alternatives_delta(GamepadAction::NavigateRight, false), 1);
        assert_eq!(alternatives_delta(GamepadAction::NavigateLeft, false), -1);
        assert_eq!(alternatives_delta(GamepadAction::NavigateDown, false), 0);
        assert_eq!(alternatives_delta(GamepadAction::NavigateDown, true), 1);
        assert_eq!(alternatives_delta(GamepadAction::NavigateUp, true), -1);
        assert_eq!(alternatives_delta(GamepadAction::NavigateRight, true), 0);
    }
}
