//! Shared Rune UI crate for InstantJPDict (desktop + Android overlay/app).
//!
//! The crate owns display models, theme tokens, pure geometry and Rune `El`
//! builders. It performs no platform I/O, DB access, networking, file access or
//! clipboard/persistence writes: hosts pass plain models/resources in and
//! receive typed actions through [`action::ActionSink`].
//!
//! Rune is re-exported so both hosts compile against the same pinned crate
//! instance.

pub use rune;

pub mod action;
pub mod alternatives;
pub mod app_ui;
pub mod entry;
pub mod fonts;
pub mod glyph;
pub mod lookup;
pub mod neighbors;
pub mod overlay;
pub mod theme;
pub mod widgets;

pub use action::{ActionQueue, ActionSink, AppAction, OverlayAction};
pub use overlay::{
    overlay_view, OverlayLayout, OverlayModel, OverlayResources, PanelKind,
};
