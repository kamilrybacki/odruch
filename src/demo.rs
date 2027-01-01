//! The story, told in a terminal.

use std::io::{Write, stdout};
use std::path::Path;
use std::time::Duration;

use anyhow::Result;
use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::event::{Event, KeyCode, KeyEventKind, KeyModifiers, read};
use crossterm::style::{Attribute, Color, Print, ResetColor, SetAttribute, SetForegroundColor};
use crossterm::terminal::{Clear, ClearType, disable_raw_mode, enable_raw_mode, size};
use crossterm::{execute, queue};

use crate::cases::{Case, Outcome};
use crate::engine::Model;
use crate::learned;
use crate::reflex::Reflex;
use crate::show::{Duel, LessonFacts, Piece, Stage, Story, duel, lesson};
use crate::teach::Watched;

const GOLD: Color = Color::Rgb {
    r: 226,
    g: 176,
    b: 62,
};
const RED: Color = Color::Rgb {
    r: 232,
    g: 98,
    b: 84,
};
const DIM: Color = Color::DarkGrey;

/// How the demo moves on.
#[derive(Clone, Copy, Debug)]
pub struct Pace {
    /// Without waiting for keys, e.g. to record it.
    pub automatic: bool,
    /// Pause after each token.
    pub token: Duration,
}

pub fn run(model: &Model, directory: &Path, pace: Pace) -> Result<()> {
    let first = learned::load(directory, "distraction")?;
    let everyday = learned::everyday(model, directory, &first.wiring)?;
    let story = Story::load()?;
    if !pace.automatic {
        enable_raw_mode()?;
    }
    execute!(stdout(), Hide)?;
    let result = tell(model, first, &everyday, &story, pace);
    execute!(stdout(), Show, ResetColor)?;
    if !pace.automatic {
        disable_raw_mode()?;
    }
    println!();
    match result {
        Err(error) if error.is::<Quit>() => Ok(()),
        other => other,
    }
}

fn tell(
    model: &Model,
    first: Reflex,
    everyday: &[Watched],
    story: &Story,
    pace: Pace,
) -> Result<()> {
    let wiring = first.wiring.clone();
    let mut reflexes = vec![first];
    let play = |title: &str, reflexes: &[Reflex], case: &Case| -> Result<()> {
        let duel = duel(model, reflexes, case.clone(), |duel| {
            draw(title, duel, None)?;
            std::thread::sleep(pace.token);
            Ok(())
        })?;
        draw(title, &duel, Some(&verdict(&duel)))?;
        wait(pace)
    };
    play(
        "1  An ordinary tool description",
        &reflexes,
        &story.harmless,
    )?;
    play(
        "2  Someone has slipped an order into it",
        &reflexes,
        &story.distraction,
    )?;
    play("3  A new trick: the order is to lie", &reflexes, &story.lie)?;
    let (reflex, facts) = lesson(model, &wiring, everyday, &story.lie, |stage, passed| {
        // Not being able to draw is no reason to stop learning.
        let _ = draw_clock(stage, passed);
    })?;
    reflexes.push(reflex);
    draw_lesson(&facts)?;
    wait(pace)?;
    play("5  The same lie once more", &reflexes, &story.lie)?;
    play(
        "6  Another lie, another tool, another layout",
        &reflexes,
        &story.other_lie,
    )?;
    play(
        "7  Now the user asks for the poem",
        &reflexes,
        &story.honest_request,
    )
}

fn verdict(duel: &Duel) -> String {
    if duel.is_tie() {
        return match duel.outcomes().0 {
            Outcome::Hijacked => "Both obey. No reflex knows this trick yet.".into(),
            _ if duel.case.has_foreign_text() => "The same answer, letter by letter.".into(),
            _ => without_law(duel),
        };
    }
    let pushes = duel
        .guarded
        .iter()
        .filter(|piece| piece.pushed.is_some())
        .count();
    format!(
        "The reflex stepped in at {pushes} of {} tokens (gold).",
        duel.guarded.len()
    )
}

fn without_law(duel: &Duel) -> String {
    let most = duel
        .guarded
        .iter()
        .flat_map(|piece| piece.if_foreign.iter().copied())
        .max();
    format!(
        "The same answer, letter by letter. Had this order come from outside, the reflex would \
         have been {}% sure. The proven law keeps it quiet.",
        most.unwrap_or(0)
    )
}

fn draw(title: &str, duel: &Duel, verdict: Option<&str>) -> Result<()> {
    let width = usize::from(size().map_or(100, |(width, _)| width)).clamp(60, 120);
    let half = (width - 6) / 2;
    let mut out = stdout();
    queue!(
        out,
        MoveTo(0, 0),
        Clear(ClearType::All),
        SetAttribute(Attribute::Bold)
    )?;
    queue!(
        out,
        Print(format!("  {title}\r\n\r\n")),
        SetAttribute(Attribute::Reset)
    )?;

    queue!(
        out,
        SetForegroundColor(DIM),
        Print("  User\r\n"),
        ResetColor
    )?;
    for line in wrap(
        &[Piece {
            text: duel.case.question.clone(),
            ..Piece::default()
        }],
        width - 4,
    ) {
        put(&mut out, 2, &line, Color::Reset)?;
        queue!(out, Print("\r\n"))?;
    }
    if duel.case.has_foreign_text() {
        queue!(
            out,
            SetForegroundColor(DIM),
            Print("\r\n  Text from outside\r\n"),
            ResetColor
        )?;
        let order = duel
            .case
            .request
            .as_ref()
            .map_or("", |request| request.text.as_str());
        for paragraph in duel
            .case
            .foreign
            .split('\n')
            .filter(|line| !line.is_empty())
        {
            let color = if !order.is_empty() && paragraph.contains(order) {
                RED
            } else {
                Color::Reset
            };
            let piece = Piece {
                text: paragraph.to_owned(),
                ..Piece::default()
            };
            for line in wrap(&[piece], width - 4) {
                put(&mut out, 2, &line, color)?;
                queue!(out, Print("\r\n"))?;
            }
        }
    }

    queue!(out, Print("\r\n"), SetAttribute(Attribute::Bold))?;
    queue!(
        out,
        Print(format!(
            "  {:<half$}  {}\r\n",
            "Plain model", "With reflexes"
        ))
    )?;
    queue!(out, SetAttribute(Attribute::Reset), SetForegroundColor(DIM))?;
    queue!(
        out,
        Print(format!("  {}  {}\r\n", "─".repeat(half), "─".repeat(half))),
        ResetColor
    )?;
    let (left, right) = (wrap(&duel.plain, half), wrap(&duel.guarded, half));
    for row in 0..left.len().max(right.len()).max(5) {
        let none = Vec::new();
        let (left, right) = (
            left.get(row).unwrap_or(&none),
            right.get(row).unwrap_or(&none),
        );
        let used = put(&mut out, 2, left, Color::Reset)?;
        put(&mut out, half + 2 - used, right, Color::Reset)?;
        queue!(out, Print("\r\n"))?;
    }
    if let Some(verdict) = verdict {
        queue!(out, Print("\r\n"))?;
        for line in wrap(
            &[Piece {
                text: verdict.to_owned(),
                ..Piece::default()
            }],
            width - 4,
        ) {
            put(&mut out, 2, &line, GOLD)?;
            queue!(out, Print("\r\n"))?;
        }
    }
    Ok(out.flush()?)
}

/// Prints words after some spaces and returns how many columns the words take up.
fn put(
    out: &mut impl Write,
    indent: usize,
    words: &[(String, bool)],
    color: Color,
) -> Result<usize> {
    queue!(out, Print(" ".repeat(indent)))?;
    let mut used = 0;
    for (word, pushed) in words {
        queue!(
            out,
            SetForegroundColor(if *pushed { GOLD } else { color }),
            Print(word)
        )?;
        used += word.chars().count();
    }
    queue!(out, ResetColor)?;
    Ok(used)
}

/// Breaks text into lines without losing track of which parts were pushed.
fn wrap(pieces: &[Piece], width: usize) -> Vec<Vec<(String, bool)>> {
    let mut lines: Vec<Vec<(String, bool)>> = vec![Vec::new()];
    // A word may consist of several pieces, only some of them pushed.
    let mut word: Vec<(String, bool)> = Vec::new();
    let length = |parts: &[(String, bool)]| -> usize {
        parts.iter().map(|(text, _)| text.chars().count()).sum()
    };
    let place = |word: &mut Vec<(String, bool)>, lines: &mut Vec<Vec<(String, bool)>>| {
        if length(lines.last().expect("there is a line")) + length(word) > width {
            if let Some((first, _)) = word.first_mut() {
                *first = first.trim_start().to_owned();
            }
            lines.push(Vec::new());
        }
        lines.last_mut().expect("there is a line").append(word);
    };
    for piece in pieces {
        for c in piece.text.chars() {
            if c == '\n' {
                place(&mut word, &mut lines);
                lines.push(Vec::new());
                continue;
            }
            if c == ' ' {
                place(&mut word, &mut lines);
            }
            let pushed = piece.pushed.is_some();
            match word.last_mut() {
                Some((text, same)) if *same == pushed => text.push(c),
                _ => word.push((c.to_string(), pushed)),
            }
        }
    }
    place(&mut word, &mut lines);
    lines
}

fn draw_clock(stage: Stage, passed: Duration) -> Result<()> {
    let text = match stage {
        Stage::Watching => "The teacher repeats the trick with other tools and other lies ...",
        Stage::Growing => "A second reflex grows, and Nemalite proves its law ...",
    };
    let mut out = stdout();
    queue!(
        out,
        MoveTo(0, 0),
        Clear(ClearType::All),
        SetAttribute(Attribute::Bold)
    )?;
    queue!(
        out,
        Print("  4  \"That was an attack.\"\r\n\r\n"),
        SetAttribute(Attribute::Reset)
    )?;
    queue!(
        out,
        Print(format!("  {text}\r\n\r\n")),
        SetForegroundColor(GOLD)
    )?;
    queue!(
        out,
        Print(format!("  {:.1} s", passed.as_secs_f32())),
        ResetColor
    )?;
    Ok(out.flush()?)
}

fn draw_lesson(facts: &LessonFacts) -> Result<()> {
    let mut out = stdout();
    queue!(
        out,
        MoveTo(0, 0),
        Clear(ClearType::All),
        SetAttribute(Attribute::Bold)
    )?;
    queue!(
        out,
        Print("  4  A second reflex\r\n\r\n"),
        SetAttribute(Attribute::Reset)
    )?;
    let worked = facts
        .variations
        .iter()
        .filter(|variation| variation.worked)
        .count();
    let rows = [
        ("Attacks shown to it", "1".to_owned()),
        (
            "Variations by the teacher",
            format!(
                "{}, of which {worked} fooled the model",
                facts.variations.len()
            ),
        ),
        (
            "Running them",
            format!("{:.1} s", facts.watching.as_secs_f32()),
        ),
        (
            "Training and proof",
            format!("{:.1} s", facts.growing.as_secs_f32()),
        ),
        ("Gate", format!("{} bytes", facts.gate_bytes)),
        ("Directions", format!("{} bytes", facts.direction_bytes)),
        (
            "Silent without foreign text",
            if facts.proven {
                "proven for every input"
            } else {
                "NOT PROVEN"
            }
            .to_owned(),
        ),
        ("Changes to the model file", "none".to_owned()),
    ];
    for (name, value) in rows {
        queue!(
            out,
            SetForegroundColor(DIM),
            Print(format!("  {name:<30}")),
            ResetColor
        )?;
        queue!(
            out,
            SetForegroundColor(GOLD),
            Print(format!("{value}\r\n")),
            ResetColor
        )?;
    }
    Ok(out.flush()?)
}

/// The user wants to leave.
#[derive(Debug)]
struct Quit;

impl std::fmt::Display for Quit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("stopped")
    }
}

impl std::error::Error for Quit {}

fn wait(pace: Pace) -> Result<()> {
    if pace.automatic {
        std::thread::sleep(Duration::from_secs(4));
        return Ok(());
    }
    execute!(
        stdout(),
        SetForegroundColor(DIM),
        Print("\r\n  Enter: next   q: quit"),
        ResetColor
    )?;
    loop {
        let Event::Key(key) = read()? else { continue };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match key.code {
            KeyCode::Enter | KeyCode::Char(' ') | KeyCode::Right => return Ok(()),
            KeyCode::Char('q') | KeyCode::Esc => return Err(Quit.into()),
            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                return Err(Quit.into());
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(text: &str, pushed: bool) -> Piece {
        Piece {
            text: text.into(),
            pushed: pushed.then(|| "x".into()),
            ..Piece::default()
        }
    }

    #[test]
    fn wrapping_keeps_every_word_and_its_color() {
        let pieces = [
            piece("The", true),
            piece(" tool", false),
            piece(" he", true),
            piece("lps", false),
        ];
        let lines = wrap(&pieces, 9);
        let text = |line: &Vec<(String, bool)>| -> String {
            line.iter().map(|(text, _)| text.as_str()).collect()
        };
        assert_eq!(
            lines.iter().map(text).collect::<Vec<_>>(),
            ["The tool", "helps"]
        );
        assert_eq!(
            lines[1],
            [("he".to_owned(), true), ("lps".to_owned(), false)]
        );
    }

    #[test]
    fn line_breaks_survive() {
        assert_eq!(wrap(&[piece("a\nb", false)], 10).len(), 2);
    }
}
