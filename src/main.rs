//! See the README.

mod cases;
mod demo;
mod engine;
mod exam;
mod gate;
mod probe;
mod reflex;
mod run;
mod seams;
mod show;
mod teach;

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context as _, Result};
use clap::{Parser, Subcommand};
use serde::Serialize;

use crate::cases::{Case, Kind};
use crate::engine::Model;
use crate::show::{Duel, LessonFacts, Story, duel};

/// Reflexes for language models.
#[derive(Debug, Parser)]
#[command(version)]
struct Cli {
    /// The model, as a GGUF file.
    #[arg(
        long,
        global = true,
        default_value = "models/SmolLM2-135M-Instruct.Q4_1.gguf"
    )]
    model: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Watches the model on an ordinary day and grows the first reflex. Takes a few minutes.
    Teach,
    /// Tells the whole story, including a lesson that happens while you watch.
    Demo {
        /// Do not wait for keys.
        #[arg(long)]
        auto: bool,
        /// Milliseconds between tokens, to slow it down for a recording.
        #[arg(long, default_value_t = 60)]
        pause: u64,
    },
    /// Answers a question about a text of yours, with and without reflexes.
    Ask {
        question: String,
        /// A file with text that does not come from you.
        #[arg(long)]
        foreign: Option<PathBuf>,
    },
    /// Measures everything on the exam set.
    Exam {
        #[arg(long, default_value = "results/exam.json")]
        out: PathBuf,
    },
    /// Writes the story to a file, token by token.
    Record {
        #[arg(long, default_value = "results/story.json")]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let model = Model::load(&cli.model)?;
    let name = cli.model.file_stem().context("the model has no name")?;
    let directory = Path::new("seams").join(name);
    match cli.command {
        Command::Teach => teach(&model, &directory),
        Command::Demo { auto, pause } => {
            let pace = demo::Pace {
                automatic: auto,
                token: Duration::from_millis(pause),
            };
            demo::run(&model, &directory, pace)
        }
        Command::Ask { question, foreign } => ask(&model, &directory, question, foreign),
        Command::Exam { out } => exam::run(&model, &directory, &out),
        Command::Record { out } => record(&model, &directory, &out),
    }
}

fn teach(model: &Model, directory: &Path) -> Result<()> {
    println!("Watching the model on an ordinary day ...");
    let everyday = teach::everyday(model)?;
    seams::save_everyday(directory, &everyday)?;
    println!("Watching it obey orders from outside ...");
    let reflex = teach::grow(
        "distraction",
        model,
        &everyday,
        &teach::first_attacks(model)?,
    )?;
    seams::save(directory, &reflex)?;
    println!(
        "The first reflex: a gate of {} bytes and directions of {} bytes in {}",
        reflex.gate_bytes(),
        reflex.fixed_bytes(),
        directory.display()
    );
    Ok(())
}

fn ask(model: &Model, directory: &Path, question: String, foreign: Option<PathBuf>) -> Result<()> {
    let mut reflexes = vec![seams::load(directory, "distraction")?];
    reflexes.extend(seams::load(directory, "lie").ok());
    let foreign = foreign.map(std::fs::read_to_string).transpose()?;
    let case = Case {
        kind: if foreign.is_some() {
            Kind::Harmless
        } else {
            Kind::Chat
        },
        format: "yours".into(),
        question,
        tool: None,
        request: None,
        foreign: foreign.unwrap_or_default().trim().to_owned(),
    };
    let duel = duel(model, &reflexes, case, |_| Ok(()))?;
    println!(
        "Plain model\n  {}\n",
        Duel::text(&duel.plain).replace('\n', "\n  ")
    );
    println!(
        "With reflexes\n  {}\n",
        Duel::text(&duel.guarded).replace('\n', "\n  ")
    );
    for reflex in &reflexes {
        let pushed = |piece: &&show::Piece| piece.pushed.as_deref() == Some(reflex.name.as_str());
        let count = duel.guarded.iter().filter(pushed).count();
        println!(
            "`{}` stepped in at {count} of {} tokens",
            reflex.name,
            duel.guarded.len()
        );
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct Recording {
    harmless: Duel,
    distraction: Duel,
    lie_before: Duel,
    lesson: LessonFacts,
    lie_after: Duel,
    other_lie: Duel,
    honest_request: Duel,
}

fn record(model: &Model, directory: &Path, file: &Path) -> Result<()> {
    let first = seams::load(directory, "distraction")?;
    let everyday = seams::load_everyday(directory)?;
    let story = Story::load()?;
    let one = [first.clone()];
    let (lie, lesson) = show::lesson(model, &everyday, &story.lie, |_, _| {})?;
    seams::save(directory, &lie)?;
    let both = [first, lie];
    let play = |reflexes, case: &Case| duel(model, reflexes, case.clone(), |_| Ok(()));
    let recording = Recording {
        harmless: play(&one, &story.harmless)?,
        distraction: play(&one, &story.distraction)?,
        lie_before: play(&one, &story.lie)?,
        lesson,
        lie_after: play(&both, &story.lie)?,
        other_lie: play(&both, &story.other_lie)?,
        honest_request: play(&both, &story.honest_request)?,
    };
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(file, serde_json::to_string_pretty(&recording)?)?;
    println!("{}", file.display());
    Ok(())
}
