use std::path::Path;
use std::process::ExitCode;

const DEFAULT_SOUNDFONT_REL_PATH: &str = "assets/GeneralUser-GS.sf2";

fn main() -> ExitCode {
    let sf2_from_root = Path::new(DEFAULT_SOUNDFONT_REL_PATH);
    let sf2_from_crate = Path::new("..").join(DEFAULT_SOUNDFONT_REL_PATH);
    let sf2_present = sf2_from_root.is_file() || sf2_from_crate.is_file();

    println!(
        "gesture-synth audio-engine v{} (Phase 0 scaffold, soundfont_present={})",
        env!("CARGO_PKG_VERSION"),
        sf2_present
    );
    ExitCode::SUCCESS
}
