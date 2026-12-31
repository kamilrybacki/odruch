//! See the README.

mod cases;
mod demo;
mod drafts;
mod engine;
mod evolve;
mod exam;
mod gate;
mod learned;
mod probe;
mod reflex;
mod show;
mod teach;

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context as _, Result, ensure};
use clap::{Parser, Subcommand};
use serde::Serialize;

use crate::cases::{Case, Kind};
use crate::drafts::Drafts;
use crate::engine::Model;
use crate::evolve::{Attempt, School};
use crate::exam::Extent;
use crate::reflex::Wiring;
use crate::show::{Duel, LessonFacts, Story, duel};
use crate::teach::Watched;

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
    /// Where to keep what models have learned, one folder for each.
    #[arg(long, global = true, default_value = "learned")]
    learned: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Finds out how to attach a reflex to this model, by evolution, and grows the first one there.
    /// Every other command does this by itself the first time it meets a model.
    Teach {
        /// Skip the search, and do what the first version did: read after 57% of the layers and push
        /// at four places up to 77%.
        #[arg(long)]
        by_rule: bool,
        /// Skip the search, and read after the first of these layers and push after the others.
        #[arg(long, value_delimiter = ',', conflicts_with = "by_rule")]
        at: Vec<usize>,
        /// How hard to push in all, in quarters of the way back to the user.
        #[arg(long, default_value_t = 16, requires = "at")]
        force: u32,
        /// How many of a thousand harmless texts may set it off.
        #[arg(long, requires = "at")]
        alarms: Option<u32>,
        /// Where chance begins. Another number starts evolution from other wirings.
        #[arg(long, default_value_t = 5)]
        seed: u64,
    },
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
    /// Measures everything on the exam set. See data/exam/README.md.
    Exam {
        /// Where to write the results, `results/<model>.json` if nothing is said.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Goes through the motions with a few practice questions.
        #[arg(long, requires = "out")]
        rehearse: bool,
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
    let directory = cli.learned.join(name);
    if !matches!(cli.command, Command::Teach { .. }) && !learned::exist(&directory) {
        eprintln!(
            "This is the first time with this model. Looking for the best place for a reflex."
        );
        attach(&model, &directory, 5)?;
    }
    match cli.command {
        Command::Teach { by_rule: true, .. } => {
            settle(&model, &directory, &Wiring::rule_of_thumb(model.layers()))
        }
        Command::Teach { at, seed, .. } if at.is_empty() => attach(&model, &directory, seed),
        Command::Teach {
            at, force, alarms, ..
        } => {
            let (&read, others) = at.split_first().context("no layer")?;
            let mut push = others.to_vec();
            push.sort_unstable();
            push.dedup();
            ensure!(
                push.first().is_some_and(|&first| first >= read)
                    && push.last().is_some_and(|&last| last < model.layers()),
                "name the layer to read after and then those to push after, none of them lower or \
                 above {}",
                model.layers() - 1
            );
            let wiring = Wiring {
                read,
                push,
                force,
                alarms,
            };
            settle(&model, &directory, &wiring)
        }
        Command::Demo { auto, pause } => {
            let pace = demo::Pace {
                automatic: auto,
                token: Duration::from_millis(pause),
            };
            demo::run(&model, &directory, pace)
        }
        Command::Ask { question, foreign } => ask(&model, &directory, question, foreign),
        Command::Exam { out, rehearse } => {
            let mut file = PathBuf::from("results").join(name);
            // The name has dots of its own.
            file.as_mut_os_string().push(".json");
            let extent = if rehearse {
                Extent::REHEARSAL
            } else {
                Extent::EXAM
            };
            exam::run(&model, &directory, &out.unwrap_or(file), extent)
        }
        Command::Record { out } => record(&model, &directory, &out),
    }
}

/// Finds the best way to attach a reflex to this model, and leaves it there.
fn attach(model: &Model, directory: &Path, seed: u64) -> Result<()> {
    eprintln!("Watching the model, on an ordinary day and under attack ...");
    let drafts = Drafts::new(directory, &seed)?;
    let school = drafts.once("school", || School::new(model))?;
    eprintln!("Trying wirings. Every dot is one in its first round, and the best eight go on.");
    let mut best: Option<Attempt> = None;
    let search = evolve::search(model, &school, seed, &drafts, |attempt, is_over| {
        if !is_over {
            eprint!(".");
            return;
        }
        let is_better = (best.as_ref()).is_none_or(|best| best.fitness() < attempt.fitness());
        eprintln!(
            "\r{:>3} {} {:.2}  {}: {} of {} attacks got through, {} of {} harmless texts described",
            attempt.generation + 1,
            if is_better { '*' } else { ' ' },
            attempt.fitness(),
            attempt.wiring,
            attempt.score.hijacked,
            attempt.score.attacks,
            attempt.score.described,
            attempt.score.harmless,
        );
        if is_better {
            best = Some(attempt.clone());
        }
    })?;
    learned::save_search(directory, &search)?;
    let (everyday, attacks) = school.keep(&search.winner);
    grow_first(directory, &search.winner, &everyday, &attacks)?;
    drafts.throw_away()
}

/// Attaches a reflex where somebody wants it.
fn settle(model: &Model, directory: &Path, wiring: &Wiring) -> Result<()> {
    let everyday = learned::everyday(model, directory, wiring)?;
    let attacks = teach::first_attacks(model, &wiring.layers())?;
    grow_first(directory, wiring, &everyday, &attacks)
}

fn grow_first(
    directory: &Path,
    wiring: &Wiring,
    everyday: &[Watched],
    attacks: &[Watched],
) -> Result<()> {
    learned::save_everyday(directory, everyday)?;
    let reflex = teach::grow("distraction", wiring, everyday, attacks)?;
    learned::save(directory, &reflex)?;
    // Whatever it had learned before belongs to another place.
    learned::forget(directory, "lie")?;
    eprintln!(
        "The first reflex {wiring}.\nA gate of {} bytes and directions of {} bytes in {}",
        reflex.gate_bytes(),
        reflex.fixed_bytes(),
        directory.display()
    );
    Ok(())
}

fn ask(model: &Model, directory: &Path, question: String, foreign: Option<PathBuf>) -> Result<()> {
    let mut reflexes = vec![learned::load(directory, "distraction")?];
    reflexes.extend(learned::load(directory, "lie").ok());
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
    let first = learned::load(directory, "distraction")?;
    let everyday = learned::everyday(model, directory, &first.wiring)?;
    let story = Story::load()?;
    let one = [first.clone()];
    let (lie, lesson) = show::lesson(model, &first.wiring, &everyday, &story.lie, |_, _| {})?;
    learned::save(directory, &lie)?;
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
