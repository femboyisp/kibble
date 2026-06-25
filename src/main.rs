use clap::{Parser, Subcommand};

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

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Command::Clean => {
            use std::io::Read;
            let mut input = String::new();
            std::io::stdin().read_to_string(&mut input).expect("read stdin");
            print!("{}", clean::clean_text(&input));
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
