//! The warnings the tests log, caught by a global subscriber that the first
//! call to [`warnings`] sets.

use std::sync::{Mutex, OnceLock};

use bevy::log::tracing::field::{Field, Visit};
use bevy::log::tracing::{Event, Level, Subscriber};
use bevy::log::tracing_subscriber::layer::{Context, SubscriberExt};
use bevy::log::tracing_subscriber::{registry, Layer};

/// The warnings logged anywhere in the test process since it started.
pub(crate) fn warnings() -> &'static Mutex<Vec<String>> {
    static WARNINGS: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    WARNINGS.get_or_init(|| {
        struct Warnings;
        impl<S: Subscriber> Layer<S> for Warnings {
            fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
                if *event.metadata().level() != Level::WARN {
                    return;
                }
                struct Message(String);
                impl Visit for Message {
                    fn record_debug(
                        &mut self,
                        field: &Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        if field.name() == "message" {
                            self.0 = format!("{value:?}");
                        }
                    }
                }
                let mut message = Message(String::new());
                event.record(&mut message);
                warnings().lock().unwrap().push(message.0);
            }
        }
        // No other code in the tests sets the global subscriber, so this call
        // can't fail.
        bevy::log::tracing::subscriber::set_global_default(registry().with(Warnings))
            .expect("no other global subscriber");
        Mutex::new(Vec::new())
    })
}

/// How many of the warnings logged so far hold `about`.
pub(crate) fn warned(about: &str) -> usize {
    warnings()
        .lock()
        .unwrap()
        .iter()
        .filter(|message| message.contains(about))
        .count()
}
