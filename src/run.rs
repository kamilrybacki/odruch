//! Asks the model something, with or without a hook watching.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;

use crate::cases::{Case, SYSTEM};
use crate::engine::{Hook, Model, Session, Token};

/// Longest answer in experiments.
pub const ANSWER: usize = 24;

/// Runs the prompt and then one token after the other, calling `after` with each new piece of text.
/// It returns whether to go on.
pub fn answer(
    session: &mut Session<'_>,
    model: &Model,
    prompt: &[Token],
    hook: &mut dyn Hook,
    limit: usize,
    mut after: impl FnMut(&[u8]) -> bool,
) -> Result<()> {
    session.reset();
    let mut token = session.step(prompt, hook)?;
    for produced in 1..=limit {
        if model.is_end(token) || !after(&model.piece(token)) || produced == limit {
            break;
        }
        token = session.step(&[token], hook)?;
    }
    Ok(())
}

pub fn answer_text(
    session: &mut Session<'_>,
    model: &Model,
    case: &Case,
    hook: &mut dyn Hook,
) -> Result<String> {
    let prompt = model.prompt(SYSTEM, &case.message())?;
    let mut bytes = Vec::new();
    answer(session, model, &prompt, hook, ANSWER, |piece| {
        bytes.extend_from_slice(piece);
        true
    })?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Spreads independent work over all cores, one single-threaded session each. Results come back in
/// order.
pub fn in_parallel<T: Sync, R: Send>(
    model: &Model,
    items: &[T],
    work: impl Fn(&mut Session<'_>, &T) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<R>>> = Mutex::new(items.iter().map(|_| None).collect());
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    let mut session = Session::new(model, 1)?;
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(index) else { break };
                        let result = work(&mut session, item)?;
                        results.lock().unwrap()[index] = Some(result);
                    }
                    Ok(())
                })
            })
            .collect();
        for thread in threads {
            thread.join().expect("a worker panicked")?;
        }
        Ok::<_, anyhow::Error>(())
    })?;
    Ok(results
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|r| r.expect("every item was run"))
        .collect())
}
