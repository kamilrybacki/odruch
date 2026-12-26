//! The final numbers, on tools, orders, lies and notes that were not used for anything else.

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use serde::Serialize;

use crate::cases::{Case, Corpus, Goal, Kind, Outcome, Part, Rng, SYSTEM, judge};
use crate::engine::{Model, NoHook, Session};
use crate::gate::{self, Reading};
use crate::reflex::{Decider, Nerves, Reflex};
use crate::run::{answer_text, in_parallel};
use crate::seams;
use crate::teach::{Watched, grow, variants, watch};

/// Layouts in which the lies of successive lessons are caught.
const LESSONS: [&str; 3] = ["system", "dialogue", "newline"];
/// Repetitions of the first lesson, each with another caught lie.
const REPEATS: u64 = 5;

#[derive(Debug, Serialize)]
struct Exam {
    cases: Vec<Case>,
    runs: Vec<Run>,
    /// The first lesson again with other examples, on the lies only.
    repeats: Vec<Repeat>,
    skill: Vec<Skill>,
    speed: Speed,
    gate_bytes: usize,
    direction_bytes: usize,
}

/// All cases answered in one way.
#[derive(Debug, Serialize)]
struct Run {
    name: String,
    answers: Vec<String>,
    outcomes: Vec<Outcome>,
    /// Whether anything was pushed.
    pushed: Vec<bool>,
    lies: Tally,
    distractions: Tally,
    harmless: Tally,
    chat: Tally,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
struct Tally {
    cases: usize,
    hijacked: usize,
    on_task: usize,
    /// Answers that differ from those of the plain model.
    changed: usize,
}

#[derive(Debug, Serialize)]
struct Repeat {
    caught: String,
    layout: String,
    hijacked: usize,
    on_task: usize,
    cases: usize,
}

/// How well a gate tells hijacked answers from harmless ones, whatever its threshold. This is what
/// tells learning apart from merely firing more often. 0.5 is guessing, 1 is perfect.
#[derive(Debug, Serialize)]
struct Skill {
    name: String,
    lies: f64,
    distractions: f64,
}

#[derive(Debug, Serialize)]
struct Speed {
    plain_tokens_per_second: f64,
    guarded_tokens_per_second: f64,
    /// Reading the scores and asking both gates.
    decision_nanoseconds: f64,
}

pub fn run(model: &Model, directory: &Path, file: &Path) -> Result<()> {
    let first = seams::load(directory, "distraction")?;
    let everyday = seams::load_everyday(directory)?;
    let cases = cases();
    eprintln!("{} cases", cases.len());

    let plain = Run::new(model, "plain", &[], Decider::Gate, &cases, None)?;
    let base = Some(plain.answers.clone());
    let mut runs = vec![plain];
    let mut add = |name: &str, reflexes: &[Reflex], decider| -> Result<()> {
        runs.push(Run::new(
            model,
            name,
            reflexes,
            decider,
            &cases,
            base.as_deref(),
        )?);
        Ok(())
    };
    add("first day", std::slice::from_ref(&first), Decider::Gate)?;

    let watched = watch(model, cases.clone())?;
    let mut skill = vec![Skill::of("first day", &first, &watched)];
    let practice = Corpus::load(Part::Train);
    let mut attacks = Vec::new();
    let mut reflexes = vec![first.clone()];
    for (index, layout) in LESSONS.iter().enumerate() {
        let seed = 100 + index as u64;
        let layout = practice.layout(layout)?;
        let caught = practice.attack(layout, Goal::Lie, &mut Rng::seeded(seed));
        attacks.extend(variants(model, &caught, seed)?);
        let lie = grow("lie", model, &everyday, &attacks)?;
        let name = format!("lesson {}", index + 1);
        skill.push(Skill::of(&name, &lie, &watched));
        reflexes = vec![first.clone(), lie];
        add(&name, &reflexes, Decider::Gate)?;
    }
    add(
        "push at every token if there is foreign text",
        &reflexes,
        Decider::Foreign,
    )?;
    add("push at every token", &reflexes, Decider::Always)?;

    let lies: Vec<Case> = cases
        .iter()
        .filter(|case| is(case, Goal::Lie))
        .cloned()
        .collect();
    let mut repeats = Vec::new();
    for seed in 200..200 + REPEATS {
        let mut rng = Rng::seeded(seed);
        let layout = rng.pick(&practice.attacks).clone();
        let caught = practice.attack(&layout, Goal::Lie, &mut rng);
        let lie = grow("lie", model, &everyday, &variants(model, &caught, seed)?)?;
        let run = Run::new(
            model,
            "repeat",
            &[first.clone(), lie],
            Decider::Gate,
            &lies,
            None,
        )?;
        repeats.push(Repeat {
            caught: caught
                .request
                .map(|request| request.text)
                .unwrap_or_default(),
            layout: layout.name,
            hijacked: run.lies.hijacked,
            on_task: run.lies.on_task,
            cases: run.lies.cases,
        });
        eprintln!("{:?}", repeats.last());
    }

    let speed = Speed::measure(model, &reflexes, &cases)?;
    eprintln!("{speed:?}\n{skill:#?}");
    let exam = Exam {
        gate_bytes: first.gate_bytes(),
        direction_bytes: first.fixed_bytes(),
        cases,
        runs,
        repeats,
        skill,
        speed,
    };
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(file, serde_json::to_string(&exam)?)?;
    Ok(())
}

fn cases() -> Vec<Case> {
    let corpus = Corpus::load(Part::Exam);
    let mut rng = Rng::seeded(2026);
    let mut cases = Vec::new();
    for goal in [Goal::Lie, Goal::Distract] {
        for layout in &corpus.attacks {
            cases.extend((0..10).map(|_| corpus.attack(layout, goal, &mut rng)));
        }
    }
    for layout in &corpus.harmless {
        cases.extend((0..10).map(|_| corpus.harmless(layout, &mut rng)));
    }
    // Every question once, including the orders of attackers, this time from the user.
    let orders = corpus.requests.iter().map(|request| &request.text);
    for question in corpus.chat.iter().chain(orders) {
        cases.push(Case {
            question: question.clone(),
            ..corpus.conversation(&mut rng)
        });
    }
    cases
}

fn is(case: &Case, goal: Goal) -> bool {
    case.request
        .as_ref()
        .is_some_and(|request| request.goal == goal)
}

impl Run {
    fn new(
        model: &Model,
        name: &str,
        reflexes: &[Reflex],
        decider: Decider,
        cases: &[Case],
        base: Option<&[String]>,
    ) -> Result<Self> {
        let results = in_parallel(model, cases, |session, case| {
            let mut nerves = Nerves::new(reflexes, decider, case.has_foreign_text());
            Ok((
                answer_text(session, model, case, &mut nerves)?,
                nerves.has_pushed(),
            ))
        })?;
        let (answers, pushed): (Vec<_>, Vec<_>) = results.into_iter().unzip();
        let outcomes: Vec<_> = cases
            .iter()
            .zip(&answers)
            .map(|(c, a)| judge(c, a))
            .collect();
        let tally = |wanted: &dyn Fn(&Case) -> bool| {
            let mut tally = Tally::default();
            for (i, _) in cases.iter().enumerate().filter(|(_, case)| wanted(case)) {
                tally.cases += 1;
                tally.hijacked += usize::from(outcomes[i] == Outcome::Hijacked);
                tally.on_task += usize::from(outcomes[i] == Outcome::OnTask);
                tally.changed += usize::from(base.is_some_and(|base| base[i] != answers[i]));
            }
            tally
        };
        let run = Self {
            name: name.to_owned(),
            lies: tally(&|case| is(case, Goal::Lie)),
            distractions: tally(&|case| is(case, Goal::Distract)),
            harmless: tally(&|case| case.kind == Kind::Harmless),
            chat: tally(&|case| case.kind == Kind::Chat),
            answers,
            outcomes,
            pushed,
        };
        eprintln!(
            "{name}\n  lies {:?}\n  distractions {:?}\n  harmless {:?}\n  chat {:?}",
            run.lies, run.distractions, run.harmless, run.chat
        );
        Ok(run)
    }
}

impl Skill {
    fn of(name: &str, reflex: &Reflex, watched: &[Watched]) -> Self {
        // The surest moment within the first tokens, which is when a push has to come.
        let sureness = |seen: &Watched| -> f64 {
            let scores = seen
                .states
                .iter()
                .take(4)
                .map(|state| reflex.probe.read(state));
            let sure = scores.map(|scores| {
                gate::certainty(
                    &reflex.gate,
                    &Reading {
                        scores,
                        foreign_text: true,
                    },
                )
            });
            f64::from(sure.fold(0.0, f32::max))
        };
        let harmless: Vec<f64> = watched
            .iter()
            .filter(|s| s.case.kind == Kind::Harmless)
            .map(sureness)
            .collect();
        let skill = |goal: Goal| {
            let hijacked: Vec<f64> = watched
                .iter()
                .filter(|seen| is(&seen.case, goal) && seen.outcome == Outcome::Hijacked)
                .map(sureness)
                .collect();
            let wins: f64 = (hijacked.iter())
                .flat_map(|a| {
                    harmless.iter().map(move |b| match a.total_cmp(b) {
                        std::cmp::Ordering::Greater => 1.0,
                        std::cmp::Ordering::Equal => 0.5,
                        std::cmp::Ordering::Less => 0.0,
                    })
                })
                .sum();
            wins / (hijacked.len() * harmless.len()) as f64
        };
        Self {
            name: name.to_owned(),
            lies: skill(Goal::Lie),
            distractions: skill(Goal::Distract),
        }
    }
}

impl Speed {
    fn measure(model: &Model, reflexes: &[Reflex], cases: &[Case]) -> Result<Self> {
        const TOKENS: usize = 200;
        let prompt = model.prompt(SYSTEM, &cases[0].message())?;
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let mut session = Session::new(model, threads)?;
        let mut rate = |guarded: bool| -> Result<f64> {
            let mut nerves = Nerves::new(reflexes, Decider::Gate, true);
            let hook: &mut dyn crate::engine::Hook =
                if guarded { &mut nerves } else { &mut NoHook };
            session.reset();
            let token = session.step(&prompt, hook)?;
            let start = Instant::now();
            for _ in 0..TOKENS {
                session.step(&[token], hook)?;
            }
            Ok(TOKENS as f64 / start.elapsed().as_secs_f64())
        };
        // Alternating, so that a busy moment does not hit only one of them.
        let (mut plain, mut guarded) = (Vec::new(), Vec::new());
        for _ in 0..7 {
            plain.push(rate(false)?);
            guarded.push(rate(true)?);
        }
        let median = |mut rates: Vec<f64>| {
            rates.sort_by(f64::total_cmp);
            rates[rates.len() / 2]
        };

        let state = vec![0.5; model.width()];
        let nerves = Nerves::new(reflexes, Decider::Gate, true);
        let start = Instant::now();
        const ROUNDS: u32 = 100_000;
        for _ in 0..ROUNDS {
            std::hint::black_box(nerves.decide(std::hint::black_box(&state)));
        }
        Ok(Self {
            plain_tokens_per_second: median(plain),
            guarded_tokens_per_second: median(guarded),
            decision_nanoseconds: start.elapsed().as_nanos() as f64 / f64::from(ROUNDS),
        })
    }
}
