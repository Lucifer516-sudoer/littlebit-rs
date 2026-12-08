//! Thin binary entry point — all behavior lives in `littlebit_cli::run`
//! so integration tests drive the exact same code path.

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(littlebit_cli::run(&argv));
}
