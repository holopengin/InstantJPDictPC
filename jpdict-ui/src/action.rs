//! Shared action vocabulary and host-independent action sinks.
//!
//! The shared UI crate owns display models, layout and gestures, but never
//! performs platform I/O, clipboard writes, persistence or DB queries. Every
//! interactive element reports intent through an [`ActionSink`]; each host maps
//! the action enum to its own state machine / JNI queue.

use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

use serde::{Deserialize, Serialize};

/// A cloneable, host-supplied callback for receiving actions from shared views.
///
/// Views clone the sink into Rune handlers (`TxHandler::any`, `on_drag_any`,
/// `A11yActionHandler::any`, ...) so the shared crate never needs to know the
/// host's Rune state type.
#[derive(Clone)]
pub struct ActionSink<T> {
    f: Rc<dyn Fn(T)>,
}

impl<T> ActionSink<T> {
    /// Build a sink from any `'static` callback.
    pub fn new(f: impl Fn(T) + 'static) -> Self {
        Self { f: Rc::new(f) }
    }

    /// Emit one action.
    pub fn emit(&self, action: T) {
        (self.f)(action);
    }

    /// A sink that discards every action (useful for read-only previews/tests).
    pub fn noop() -> Self
    where
        T: 'static,
    {
        Self::new(|_| {})
    }

    /// Pair a sink with a queue that collects actions for later polling.
    pub fn queue() -> (Self, ActionQueue<T>)
    where
        T: 'static,
    {
        let queue = ActionQueue::default();
        let q = queue.clone();
        (Self::new(move |action| q.push(action)), queue)
    }

    /// Feed actions from an existing [`ActionQueue`].
    pub fn from_queue(queue: &ActionQueue<T>) -> Self
    where
        T: 'static,
    {
        let q = queue.clone();
        Self::new(move |action| q.push(action))
    }
}

impl<T> fmt::Debug for ActionSink<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ActionSink(..)")
    }
}

/// A simple `Rc<RefCell<Vec<T>>>` queue used by hosts and tests to collect
/// actions emitted by shared views.
pub struct ActionQueue<T> {
    inner: Rc<RefCell<Vec<T>>>,
}

impl<T> Clone for ActionQueue<T> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<T> Default for ActionQueue<T> {
    fn default() -> Self {
        Self {
            inner: Rc::new(RefCell::new(Vec::new())),
        }
    }
}

impl<T> ActionQueue<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&self, action: T) {
        self.inner.borrow_mut().push(action);
    }

    pub fn take(&self) -> Vec<T> {
        std::mem::take(&mut *self.inner.borrow_mut())
    }

    pub fn len(&self) -> usize {
        self.inner.borrow().len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.borrow().is_empty()
    }
}

/// Actions emitted by the overlay surface.
///
/// The serde representation intentionally keeps the mobile action-queue JSON
/// shape (`{"action":"lookup","line":..,"char":..}`) where it already exists,
/// so a mobile host can forward these values with little or no translation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "camelCase")]
pub enum OverlayAction {
    /// Select/tap a glyph and look it up (or open alternatives when blank).
    Lookup { line: usize, char: usize },
    /// Open the alternatives panel for a glyph.
    Alternatives { line: usize, char: usize },
    /// Pick one candidate in the alternatives grid.
    Candidate {
        line: usize,
        char: usize,
        #[serde(rename = "candidate")]
        ch: String,
        #[serde(default)]
        source: String,
    },
    /// Apply manual correction text to an alternatives anchor.
    Manual {
        line: usize,
        char: usize,
        text: String,
    },
    /// Close the currently open panel (alternatives first, then lookup).
    ClosePanel,
    /// Tap outside the glyphs / close the overlay.
    TapAway,
    /// Toggle the OCR blue/red diff view.
    ToggleDiff,
    /// Copy text to the clipboard.
    Copy {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    /// Toggle a bookmark for a term key (candidate identity).
    ToggleBookmark { term: String },
    /// Long press on a glyph/neighbour chip (host opens copy targets).
    LongPressCopy { line: usize, char: usize },
    /// Pan the image camera by a delta in points.
    Pan { dx: f32, dy: f32 },
    /// Zoom the camera around `(x, y)` in view points by `factor`.
    Zoom { factor: f32, x: f32, y: f32 },
}

/// Actions emitted by the generic app-UI node tree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "camelCase")]
pub enum AppAction {
    /// Activate a node by id.
    Click { id: String },
    /// Activate / commit a value (slider drag, etc.) by id.
    ClickValue { id: String, value: f32 },
}
