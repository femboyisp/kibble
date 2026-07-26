//! Bin-only terminal UX: a single place that owns kibble's color + visual language.
//! Decoration is gated so piped / --json / non-TTY output stays byte-identical.

use std::io::IsTerminal;
use std::sync::OnceLock;

use owo_colors::OwoColorize;

/// Color decisions per output stream, set once in `main` before dispatch.
/// Separate stdout/stderr decisions because the streams are independently
/// redirectable — `kibble cmd 2>log` must not leak ANSI into `log` while stdout
/// is still a TTY, and vice-versa. Each stream gates on its own TTY status.
static COLOR_STDOUT: OnceLock<bool> = OnceLock::new();
static COLOR_STDERR: OnceLock<bool> = OnceLock::new();

/// `--color <when>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColorWhen { Auto, Always, Never }

/// Pure color decision — testable without touching globals.
pub fn resolve_use_color(when: ColorWhen, is_tty: bool, no_color_set: bool) -> bool {
    match when {
        ColorWhen::Always => true,
        ColorWhen::Never => false,
        ColorWhen::Auto => is_tty && !no_color_set,
    }
}

/// Compute + store the per-stream color decisions once, at startup.
pub fn init_color(when: ColorWhen) {
    let no_color = std::env::var_os("NO_COLOR").is_some();
    let _ = COLOR_STDOUT.set(resolve_use_color(when, std::io::stdout().is_terminal(), no_color));
    let _ = COLOR_STDERR.set(resolve_use_color(when, std::io::stderr().is_terminal(), no_color));
}

fn color_stdout() -> bool { *COLOR_STDOUT.get().unwrap_or(&false) }
fn color_stderr() -> bool { *COLOR_STDERR.get().unwrap_or(&false) }

pub fn fmt_ok(msg: &str, color: bool) -> String {
    if color { format!("{} {}", "🦴".green(), msg) } else { msg.to_string() }
}
pub fn fmt_err(msg: &str, color: bool) -> String {
    if color { format!("{} {}", "✗".red().bold(), msg) } else { msg.to_string() }
}
pub fn fmt_warn(msg: &str, color: bool) -> String {
    if color { format!("{} {}", "!".yellow().bold(), msg) } else { msg.to_string() }
}
pub fn fmt_hint(next: &str, color: bool) -> String {
    if color { format!("  {} {}", "try:".magenta().bold(), next) } else { format!("  try: {next}") }
}
pub fn fmt_note(msg: &str, color: bool) -> String {
    if color { format!("{}", msg.dimmed()) } else { msg.to_string() }
}

/// Print helpers — ok/note to stdout; warn/err/hint to stderr (so data on stdout stays clean).
/// Each gates on its own stream's color decision.
/// The bare-`kibble` greeting (points a newcomer to `init`). The 🦴 accent shows
/// only when stdout is colored, so `kibble | cat` stays emoji-free.
pub fn greet() {
    let face = if color_stdout() { "U・ᴥ・U  🦴  " } else { "" };
    println!("  {face}new here?");
    println!("    get started:  kibble init");
    println!("    then:         kibble index examples && kibble search \"ownership\"");
    println!("    all commands: kibble --help");
}

pub fn ok(msg: &str)   { println!("{}", fmt_ok(msg, color_stdout())); }
pub fn note(msg: &str) { println!("{}", fmt_note(msg, color_stdout())); }
pub fn warn(msg: &str) { eprintln!("{}", fmt_warn(msg, color_stderr())); }
pub fn err(msg: &str)  { eprintln!("{}", fmt_err(msg, color_stderr())); }
pub fn hint(next: &str){ eprintln!("{}", fmt_hint(next, color_stderr())); }

/// A stderr spinner for long operations. Returns None when decoration is gated off
/// (piped / non-TTY / --color=never) so machine output is never touched.
pub fn spinner(msg: &str) -> Option<indicatif::ProgressBar> {
    if !color_stderr() { return None; }
    let pb = indicatif::ProgressBar::new_spinner();
    pb.set_draw_target(indicatif::ProgressDrawTarget::stderr());
    pb.enable_steady_tick(std::time::Duration::from_millis(90));
    pb.set_message(msg.to_string());
    Some(pb)
}

/// Clear a spinner (if any). Call before printing the final ui::ok line.
pub fn finish(pb: Option<indicatif::ProgressBar>) {
    if let Some(pb) = pb { pb.finish_and_clear(); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_when_color_off() {
        // With color OFF, formatters return exactly the message + fixed prefix, no ANSI, no emoji.
        assert_eq!(fmt_ok("indexed 4 docs", false), "indexed 4 docs");
        assert_eq!(fmt_err("no index yet", false), "no index yet");
        assert_eq!(fmt_hint("kibble search \"x\"", false), "  try: kibble search \"x\"");
        assert_eq!(fmt_warn("nothing matched", false), "nothing matched");
        // No ESC byte, no emoji glyph anywhere.
        for s in [fmt_ok("m", false), fmt_err("m", false), fmt_warn("m", false), fmt_hint("m", false), fmt_note("m", false)] {
            assert!(!s.contains('\u{1b}'), "plain output must have no ANSI: {s:?}");
            assert!(!s.contains('🦴') && !s.contains('✗'), "plain output must have no emoji: {s:?}");
        }
    }

    #[test]
    fn decorated_when_color_on() {
        // With color ON, output carries ANSI and the 🦴 accent on ok.
        let ok = fmt_ok("indexed 4 docs", true);
        assert!(ok.contains('\u{1b}'), "colored output should have ANSI");
        assert!(ok.contains("🦴"), "ok should carry the bone accent");
        assert!(fmt_ok("indexed 4 docs", true).contains("indexed 4 docs"));
    }

    #[test]
    fn resolve_never_and_no_color_force_plain() {
        assert!(!resolve_use_color(ColorWhen::Never, true, false));   // never wins even on TTY
        assert!(!resolve_use_color(ColorWhen::Auto, true, true));     // NO_COLOR set -> plain
        assert!(!resolve_use_color(ColorWhen::Auto, false, false));   // not a TTY -> plain
        assert!(resolve_use_color(ColorWhen::Auto, true, false));     // TTY + no NO_COLOR -> color
        assert!(resolve_use_color(ColorWhen::Always, false, true));   // always wins even piped+NO_COLOR
    }
}
