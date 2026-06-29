use clap::{Parser, Subcommand};

mod caps;
mod mega;
mod serve;
mod eval;
mod web;
mod git;
mod codebase;
mod config;
mod dataset;
mod net;
mod build;
mod catalog;
mod clean;
mod corpus;
mod ingest;
mod text;
mod pack;
mod fetch;
mod extract;

#[derive(Parser)]
#[command(
    name = "kirby",
    version,
    about = "consume anything, gain its powers — a fast ingestion & dataset toolkit",
    before_help = "  (っ◔◡◔)づ  ⭐ kirby ⭐  — inhale · copy · cook"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Apply text cleaning rules to stdin, writing the result to stdout.
    Clean,
    /// Build the training-dataset JSONL from ingested raw docs.
    Build,
    /// Pack the build output into a Kaggle dataset bundle (reads [pack] in kirby.toml).
    Pack,
    /// Score a trained adapter's voice fidelity (reads [eval] in kirby.toml).
    Eval,
    /// Ingest local sources (twitter, textfiles) into data/raw/me/.
    Ingest {
        /// Which source to ingest.
        #[arg(value_enum)]
        source: IngestSource,
    },
    /// Run the ingest HTTP API (POST /ingest, GET /jobs/{id}); needs KIRBY_API_TOKEN.
    Serve,
    /// Fetch a URL (http file/dir, HuggingFace dataset, git, archive) into the ingest tree.
    Fetch {
        /// URL to fetch.
        url: String,
        /// Optional bundle name (default: a slug of the URL).
        #[arg(long)]
        name: Option<String>,
    },
    /// Extract text from artifacts (image OCR, audio transcription, html/text) into data/extracted/.
    Extract {
        /// File or directory of artifacts to extract.
        path: String,
        /// Output dir override (default: [extract].out).
        #[arg(long)]
        out: Option<String>,
        /// Skip artifacts whose type isn't supported yet instead of erroring.
        #[arg(long)]
        skip_unsupported: bool,
    },
}

#[derive(clap::ValueEnum, Clone)]
enum IngestSource {
    Twitter,
    Textfiles,
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    match cli.command {
        Command::Clean => {
            use std::io::Read;
            let mut input = String::new();
            std::io::stdin().read_to_string(&mut input).expect("read stdin");
            print!("{}", clean::clean_text(&input));
        }
        Command::Build => {
            let stats = build::run_build(std::path::Path::new(".")).await.expect("build");
            println!(
                "Build complete: {} docs -> train {} / valid {} / test {}",
                stats.total_documents, stats.train, stats.valid, stats.test
            );
            for (name, t, v, te) in &stats.sources {
                println!("  source {name}: train {t} / valid {v} / test {te}");
            }
        }
        Command::Pack => {
            pack::run_pack(std::path::Path::new(".")).expect("pack");
        }
        Command::Eval => {
            let s = eval::run_eval(std::path::Path::new(".")).await.expect("eval");
            println!(
                "Eval complete: {} samples, {} judge-scored, mean voice-fidelity {:.3}",
                s.n_total, s.n_judge_scored, s.mean_blended
            );
        }
        Command::Serve => {
            serve::run_serve(std::path::Path::new(".")).await.expect("serve");
        }
        Command::Fetch { url, name } => {
            fetch::run_fetch(std::path::Path::new("."), &url, name.as_deref())
                .await
                .expect("fetch");
        }
        Command::Extract { path, out, skip_unsupported } => {
            let n = extract::run_extract(std::path::Path::new("."), std::path::Path::new(&path), out.as_deref(), skip_unsupported)
                .await
                .expect("extract");
            println!("Extracted {n} artifact(s) -> data/extracted (or --out)");
        }
        Command::Ingest { source } => {
            use std::path::Path;
            match source {
                IngestSource::Twitter => {
                    let n = ingest::ingest_twitter(
                        Path::new("twitter/data"),
                        Path::new("data/raw/me/twitter"),
                    )
                    .expect("ingest twitter");
                    println!("Wrote {n} tweet files to data/raw/me/twitter");
                }
                IngestSource::Textfiles => {
                    let n = ingest::ingest_textfiles(
                        Path::new("textfiles"),
                        Path::new("data/raw/me/textfiles"),
                    )
                    .expect("ingest textfiles");
                    println!("Wrote {n} textfiles to data/raw/me/textfiles");
                }
            }
        }
    }
}
