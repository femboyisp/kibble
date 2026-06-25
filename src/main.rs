use clap::{Parser, Subcommand};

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

#[derive(Parser)]
#[command(name = "kirby", about = "Style-tuning data toolkit")]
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
    /// Ingest local sources (twitter, textfiles) into data/raw/me/.
    Ingest {
        /// Which source to ingest.
        #[arg(value_enum)]
        source: IngestSource,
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
            // Construct the proxy-aware client now so the proxy contract holds from day one
            // (no requests are made until web/codebase sources land in 2.5b/2.5c).
            let cfg = config::load_config(std::path::Path::new("kirby.toml"));
            let proxy = net::resolve_proxy(cfg.network.proxy.as_deref(), |k| std::env::var(k).ok());
            let _client = net::build_client(proxy.as_deref()).expect("build http client");
            let stats = build::run_build(std::path::Path::new(".")).expect("build");
            println!(
                "Build complete: {} docs -> train {} / valid {} / test {}",
                stats.total_documents, stats.train, stats.valid, stats.test
            );
            for (name, t, v, te) in &stats.sources {
                println!("  source {name}: train {t} / valid {v} / test {te}");
            }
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
