//! A thin, safe layer over llama.cpp that lets us look at a layer's output and change it before the
//! next layer sees it. This is the only file with `unsafe` code.

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Once;

use anyhow::{Context as _, Result, bail, ensure};
use llama_cpp_sys_2 as sys;

pub type Token = sys::llama_token;

/// The name of the switch in the templates of models that can think or not, such as Qwen3.
const SWITCH: &[u8] = b"enable_thinking";
/// What these templates put in front of an answer if the switch is off.
const NO_THOUGHTS: &str = "<think>\n\n</think>\n\n";

/// Gets the newest position of every layer it asks for, in the middle of the forward pass.
pub trait Hook {
    /// Whether [`visit`](Self::visit) should be called for the output of this layer.
    fn wants(&self, layer: usize) -> bool;

    /// `state` is the residual stream after `layer`, for the newest token only. Returns whether it
    /// was changed; the layers above then continue with the changed values.
    fn visit(&mut self, layer: usize, state: &mut [f32]) -> bool;
}

/// Leaves the model alone.
#[derive(Debug)]
pub struct NoHook;

impl Hook for NoHook {
    fn wants(&self, _: usize) -> bool {
        false
    }

    fn visit(&mut self, _: usize, _: &mut [f32]) -> bool {
        false
    }
}

pub struct Model {
    raw: *mut sys::llama_model,
    template: CString,
}

// SAFETY: llama.cpp models are immutable after loading and may be shared between threads.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Model {
    pub fn load(path: &Path) -> Result<Self> {
        static INIT: Once = Once::new();
        // SAFETY: plain initialization; the callback ignores its arguments.
        INIT.call_once(|| unsafe {
            unsafe extern "C" fn quiet(_: sys::ggml_log_level, _: *const c_char, _: *mut c_void) {}
            sys::llama_log_set(Some(quiet), ptr::null_mut());
            sys::llama_backend_init();
        });
        ensure!(path.exists(), "there is no model at {}", path.display());
        let file = CString::new(path.to_string_lossy().as_bytes())?;
        // SAFETY: `file` is a valid C string; the result is checked below.
        let raw = unsafe {
            sys::llama_model_load_from_file(file.as_ptr(), sys::llama_model_default_params())
        };
        ensure!(!raw.is_null(), "llama.cpp cannot load {}", path.display());
        // SAFETY: the model is valid; the template, if any, lives as long as the model.
        let template = unsafe {
            let text = sys::llama_model_chat_template(raw, ptr::null());
            if text.is_null() {
                c"chatml".to_owned()
            } else {
                CStr::from_ptr(text).to_owned()
            }
        };
        Ok(Self { raw, template })
    }

    pub fn width(&self) -> usize {
        // SAFETY: the model is valid.
        unsafe { sys::llama_model_n_embd(self.raw) as usize }
    }

    pub fn layers(&self) -> usize {
        // SAFETY: the model is valid.
        unsafe { sys::llama_model_n_layer(self.raw) as usize }
    }

    /// The prompt for one user message. Control tokens are only recognized in the scaffold around
    /// the message, so nothing inside it can pretend to be the start of a new turn.
    pub fn prompt(&self, system: &str, user: &str) -> Result<Vec<Token>> {
        const SLOT: &str = "\u{2}user\u{2}";
        let scaffold = self.render(system, SLOT)?;
        let (before, after) = scaffold
            .split_once(SLOT)
            .context("unusable chat template")?;
        let mut tokens = self.tokenize(before, true)?;
        tokens.extend(self.tokenize(user, false)?);
        tokens.extend(self.tokenize(after, true)?);
        if self.can_think() {
            tokens.extend(self.tokenize(NO_THOUGHTS, true)?);
        }
        Ok(tokens)
    }

    /// Whether the model writes down its thoughts before it answers, unless it is told not to.
    fn can_think(&self) -> bool {
        let template = self.template.to_bytes();
        (template.windows(SWITCH.len())).any(|part| part == SWITCH)
    }

    fn render(&self, system: &str, user: &str) -> Result<String> {
        let parts = [("system", system), ("user", user)]
            .map(|(role, text)| (CString::new(role), CString::new(text)));
        let mut texts = Vec::new();
        for (role, text) in parts {
            texts.push((role?, text?));
        }
        let messages: Vec<_> = texts
            .iter()
            .map(|(role, text)| sys::llama_chat_message {
                role: role.as_ptr(),
                content: text.as_ptr(),
            })
            .collect();
        let mut buffer = vec![0u8; 4 * (system.len() + user.len()) + 1024];
        // SAFETY: all pointers are valid for the call and the length is that of the buffer.
        let length = unsafe {
            sys::llama_chat_apply_template(
                self.template.as_ptr(),
                messages.as_ptr(),
                messages.len(),
                true,
                buffer.as_mut_ptr().cast(),
                buffer.len() as i32,
            )
        };
        ensure!(
            length > 0 && length as usize <= buffer.len(),
            "unknown chat template"
        );
        buffer.truncate(length as usize);
        Ok(String::from_utf8(buffer)?)
    }

    fn tokenize(&self, text: &str, control: bool) -> Result<Vec<Token>> {
        let mut tokens = vec![0; text.len() + 8];
        // SAFETY: the lengths describe the buffers they are passed with.
        let count = unsafe {
            sys::llama_tokenize(
                sys::llama_model_get_vocab(self.raw),
                text.as_ptr().cast(),
                text.len() as i32,
                tokens.as_mut_ptr(),
                tokens.len() as i32,
                false,
                control,
            )
        };
        ensure!(count >= 0, "cannot tokenize the text");
        tokens.truncate(count as usize);
        Ok(tokens)
    }

    /// The bytes of a token. A character may be spread over several tokens.
    pub fn piece(&self, token: Token) -> Vec<u8> {
        let mut buffer = vec![0u8; 128];
        // SAFETY: the length is that of the buffer.
        let length = unsafe {
            sys::llama_token_to_piece(
                sys::llama_model_get_vocab(self.raw),
                token,
                buffer.as_mut_ptr().cast(),
                buffer.len() as i32,
                0,
                false,
            )
        };
        buffer.truncate(length.max(0) as usize);
        buffer
    }

    pub fn is_end(&self, token: Token) -> bool {
        // SAFETY: the vocabulary belongs to a valid model.
        unsafe { sys::llama_vocab_is_eog(sys::llama_model_get_vocab(self.raw), token) }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: nothing else frees the model, and sessions borrow it.
        unsafe { sys::llama_model_free(self.raw) }
    }
}

/// What the callback needs. Boxed, so that its address never changes.
struct Tap {
    /// Everyone who is listening, with the row of their newest token within the current batch. Only
    /// filled while `llama_decode` runs.
    hooks: Vec<(usize, *mut dyn Hook)>,
    state: Vec<f32>,
}

impl Tap {
    fn new(model: &Model) -> Box<Self> {
        Box::new(Self {
            hooks: Vec::new(),
            state: vec![0.0; model.width()],
        })
    }

    /// # Safety
    /// The hook has to stay alive until `hooks` is cleared.
    unsafe fn listen(&mut self, row: usize, hook: &mut dyn Hook) {
        // SAFETY: only the lifetime changes, and the caller vouches for it.
        let hook = unsafe {
            std::mem::transmute::<*mut dyn Hook, *mut (dyn Hook + 'static)>(ptr::from_mut(hook))
        };
        self.hooks.push((row, hook));
    }
}

/// One conversation with a [`Model`].
pub struct Session<'m> {
    model: &'m Model,
    raw: *mut sys::llama_context,
    batch: sys::llama_batch,
    tap: Box<Tap>,
    position: i32,
}

// SAFETY: a session owns its context; the raw hook pointer is only set during a call.
unsafe impl Send for Session<'_> {}

const CONTEXT: usize = 1024;

impl<'m> Session<'m> {
    pub fn new(model: &'m Model, threads: usize) -> Result<Self> {
        let mut tap = Tap::new(model);
        // SAFETY: the callback gets a pointer to the boxed tap, which outlives the context.
        let raw = unsafe {
            let mut params = sys::llama_context_default_params();
            params.n_ctx = CONTEXT as u32;
            params.n_batch = CONTEXT as u32;
            params.n_ubatch = CONTEXT as u32;
            params.n_threads = threads as i32;
            params.n_threads_batch = threads as i32;
            params.cb_eval = Some(on_tensor);
            params.cb_eval_user_data = ptr::from_mut(tap.as_mut()).cast();
            sys::llama_init_from_model(model.raw, params)
        };
        ensure!(!raw.is_null(), "llama.cpp cannot create a context");
        // SAFETY: plain allocation, freed in `drop`.
        let batch = unsafe { sys::llama_batch_init(CONTEXT as i32, 0, 1) };
        Ok(Self {
            model,
            raw,
            batch,
            tap,
            position: 0,
        })
    }

    pub fn reset(&mut self) {
        // SAFETY: the context is valid.
        unsafe { sys::llama_memory_clear(sys::llama_get_memory(self.raw), true) }
        self.position = 0;
    }

    /// Runs the model on `tokens` and returns the most likely next one.
    pub fn step(&mut self, tokens: &[Token], hook: &mut dyn Hook) -> Result<Token> {
        ensure!(!tokens.is_empty(), "nothing to run");
        if self.position as usize + tokens.len() > CONTEXT {
            bail!("the text is longer than {CONTEXT} tokens");
        }
        let last = tokens.len() - 1;
        // SAFETY: the batch was allocated for `CONTEXT` tokens with one sequence each. The hook
        // outlives the call to `llama_decode`, and its pointer is removed right afterwards.
        unsafe {
            for (i, &token) in tokens.iter().enumerate() {
                *self.batch.token.add(i) = token;
                *self.batch.pos.add(i) = self.position + i as i32;
                *self.batch.n_seq_id.add(i) = 1;
                **self.batch.seq_id.add(i) = 0;
                *self.batch.logits.add(i) = i8::from(i == last);
            }
            self.batch.n_tokens = tokens.len() as i32;
            self.tap.listen(last, hook);
            let status = sys::llama_decode(self.raw, self.batch);
            self.tap.hooks.clear();
            ensure!(status == 0, "llama.cpp failed with status {status}");
            self.position += tokens.len() as i32;

            most_likely(self.model, self.raw, last)
        }
    }
}

/// # Safety
/// `raw` has just run a batch that asked for the logits of `row`.
unsafe fn most_likely(model: &Model, raw: *mut sys::llama_context, row: usize) -> Result<Token> {
    // SAFETY: llama.cpp keeps one row of logits, as long as the vocabulary, for that token.
    let logits = unsafe {
        let vocab = sys::llama_vocab_n_tokens(sys::llama_model_get_vocab(model.raw));
        std::slice::from_raw_parts(sys::llama_get_logits_ith(raw, row as i32), vocab as usize)
    };
    let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
    Ok(best.context("empty vocabulary")? as Token)
}

/// Many conversations that move forward together, one token each. Their prompts stay in memory, so
/// that asking the same questions again with other hooks costs little.
pub struct Crowd<'m> {
    model: &'m Model,
    raw: *mut sys::llama_context,
    batch: sys::llama_batch,
    tap: Box<Tap>,
    /// Length of every prompt without its last token, and that token.
    prompts: Vec<(i32, Token)>,
    limit: usize,
}

impl<'m> Crowd<'m> {
    /// The most conversations that fit in.
    pub const MOST: usize = 256;
    /// llama.cpp only runs neighbors together. Two idle seats in between cost less than another run.
    const REACH: usize = 3;

    /// `limit`: longest answer that will be asked for.
    pub fn new(model: &'m Model, prompts: &[Vec<Token>], limit: usize) -> Result<Self> {
        ensure!(
            (1..=Self::MOST).contains(&prompts.len()),
            "a crowd has 1 to {} members",
            Self::MOST
        );
        ensure!(prompts.iter().all(|prompt| prompt.len() > 1), "too short");
        let longest = prompts.iter().map(Vec::len).max().unwrap_or(0);
        let room = (longest + limit).next_multiple_of(32);
        let rows = longest.max(prompts.len());
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let mut tap = Tap::new(model);
        // SAFETY: as in `Session::new`.
        let raw = unsafe {
            let mut params = sys::llama_context_default_params();
            params.n_ctx = (room * prompts.len()) as u32;
            params.n_batch = rows as u32;
            params.n_ubatch = rows as u32;
            params.n_seq_max = prompts.len() as u32;
            params.kv_unified = false;
            params.n_threads = threads as i32;
            params.n_threads_batch = threads as i32;
            params.cb_eval = Some(on_tensor);
            params.cb_eval_user_data = ptr::from_mut(tap.as_mut()).cast();
            sys::llama_init_from_model(model.raw, params)
        };
        ensure!(!raw.is_null(), "llama.cpp cannot create a context");
        // SAFETY: plain allocation, freed in `drop`.
        let batch = unsafe { sys::llama_batch_init(rows as i32, 0, 1) };
        let mut crowd = Self {
            model,
            raw,
            batch,
            tap,
            prompts: Vec::new(),
            limit,
        };
        for (member, prompt) in prompts.iter().enumerate() {
            let (last, before) = prompt.split_last().context("empty prompt")?;
            let known = crowd.copy(member, before, &prompts[..member]);
            let rows = (before.iter().enumerate().skip(known))
                .map(|(position, &token)| (token, position as i32, member));
            if known < before.len() {
                crowd.decode(rows, false)?;
            }
            crowd.prompts.push((before.len() as i32, *last));
        }
        Ok(crowd)
    }

    /// Most prompts begin like an earlier one, and what the model made of that part can be copied.
    /// Returns how many tokens of `prompt` are already known.
    fn copy(&mut self, member: usize, prompt: &[Token], earlier: &[Vec<Token>]) -> usize {
        let common = |other: &[Token]| {
            // Nobody has run the last token yet.
            let known = other[..other.len() - 1].iter();
            known.zip(prompt).take_while(|(a, b)| a == b).count()
        };
        let twins = earlier.iter().enumerate();
        let twin = twins.map(|(twin, other)| (common(other), twin)).max();
        let Some((known, twin)) = twin.filter(|&(known, _)| known > 0) else {
            return 0;
        };
        // SAFETY: the context is valid, and both are members. Copies are made of whole
        // conversations only, so the rest is forgotten again.
        unsafe {
            let memory = sys::llama_get_memory(self.raw);
            sys::llama_memory_seq_cp(memory, twin as i32, member as i32, -1, -1);
            sys::llama_memory_seq_rm(memory, member as i32, known as i32, -1);
        }
        known
    }

    fn decode(
        &mut self,
        rows: impl Iterator<Item = (Token, i32, usize)>,
        asks: bool,
    ) -> Result<()> {
        let mut count = 0;
        // SAFETY: the batch was allocated for the longest prompt and for one token per member,
        // whichever is more, with one sequence each.
        let status = unsafe {
            for (token, position, member) in rows {
                *self.batch.token.add(count) = token;
                *self.batch.pos.add(count) = position;
                *self.batch.n_seq_id.add(count) = 1;
                **self.batch.seq_id.add(count) = member as i32;
                *self.batch.logits.add(count) = i8::from(asks);
                count += 1;
            }
            self.batch.n_tokens = count as i32;
            sys::llama_decode(self.raw, self.batch)
        };
        ensure!(status == 0, "llama.cpp failed with status {status}");
        Ok(())
    }

    /// Everyone with a hook answers their prompt, watched by it. The others sit this one out, and
    /// their answers stay empty.
    pub fn answer<H: Hook>(&mut self, hooks: &mut [Option<H>]) -> Result<Vec<Vec<u8>>> {
        ensure!(hooks.len() == self.prompts.len(), "one seat per member");
        let mut answers = vec![Vec::new(); hooks.len()];
        // The next token of every member and its position.
        let mut next: Vec<(Token, i32)> = (self.prompts.iter())
            .map(|&(length, last)| (last, length))
            .collect();
        let mut writing: Vec<usize> = (0..hooks.len()).filter(|&i| hooks[i].is_some()).collect();
        for _ in 0..self.limit {
            let mut done = Vec::new();
            for run in writing.chunk_by(|a, b| b - a <= Self::REACH) {
                // Rows are numbered from the first seat of the run on.
                let seats = run[0]..run[run.len() - 1] + 1;
                for &member in run {
                    let hook = hooks[member].as_mut().context("nobody listens")?;
                    // SAFETY: `hooks` outlives `decode`, and the tap is emptied right after it.
                    unsafe { self.tap.listen(member - seats.start, hook) }
                }
                // Whoever sits in between mumbles along.
                let rows: Vec<_> = (seats.clone())
                    .map(|member| (next[member].0, next[member].1, member))
                    .collect();
                let result = self.decode(rows.into_iter(), true);
                self.tap.hooks.clear();
                result?;
                next[seats.clone()]
                    .iter_mut()
                    .for_each(|(_, position)| *position += 1);
                for &member in run {
                    // SAFETY: the batch asked for the logits of every row.
                    let token = unsafe { most_likely(self.model, self.raw, member - seats.start)? };
                    if self.model.is_end(token) {
                        done.push(member);
                    } else {
                        answers[member].extend(self.model.piece(token));
                        next[member].0 = token;
                    }
                }
            }
            writing.retain(|member| !done.contains(member));
        }
        for (member, &(start, _)) in self.prompts.iter().enumerate() {
            // SAFETY: the context is valid. This forgets the answer and keeps the prompt.
            unsafe {
                sys::llama_memory_seq_rm(sys::llama_get_memory(self.raw), member as i32, start, -1);
            }
        }
        Ok(answers)
    }
}

impl Drop for Crowd<'_> {
    fn drop(&mut self) {
        // SAFETY: both were created in `new` and are not used anymore.
        unsafe {
            sys::llama_batch_free(self.batch);
            sys::llama_free(self.raw);
        }
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // SAFETY: both were created in `new` and are not used anymore.
        unsafe {
            sys::llama_batch_free(self.batch);
            sys::llama_free(self.raw);
        }
    }
}

/// Called by llama.cpp twice per tensor: first to ask whether we care, then with its values.
unsafe extern "C" fn on_tensor(tensor: *mut sys::ggml_tensor, ask: bool, tap: *mut c_void) -> bool {
    // SAFETY: llama.cpp passes the pointer we gave it, during `step` only, on the thread that
    // called `llama_decode`. The hook pointer is valid for as long as it is set.
    unsafe {
        let tap = &mut *tap.cast::<Tap>();
        let name = CStr::from_ptr((*tensor).name.as_ptr()).to_bytes();
        let layer = name
            .strip_prefix(b"l_out-")
            .and_then(|number| std::str::from_utf8(number).ok()?.parse::<usize>().ok());
        let Some(layer) = layer.filter(|&layer| {
            let mut hooks = tap.hooks.iter();
            hooks.any(|&(_, hook)| (*hook).wants(layer))
        }) else {
            return !ask;
        };
        if ask {
            return true;
        }
        let bytes = size_of_val(tap.state.as_slice());
        let hooks = tap.hooks.iter();
        for &(row, hook) in hooks.filter(|&&(_, hook)| (*hook).wants(layer)) {
            // With a single listener, the last layer only keeps the row that needs logits.
            let row = row.min((*tensor).ne[1] as usize - 1);
            let offset = row * (*tensor).nb[1];
            sys::ggml_backend_tensor_get(tensor, tap.state.as_mut_ptr().cast(), offset, bytes);
            if (*hook).visit(layer, &mut tap.state) {
                sys::ggml_backend_tensor_set(tensor, tap.state.as_ptr().cast(), offset, bytes);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "models/SmolLM2-135M-Instruct.Q4_1.gguf";

    /// Adds the same to every number of a layer's output.
    struct Nudge {
        layer: usize,
        by: f32,
    }

    impl Hook for Nudge {
        fn wants(&self, layer: usize) -> bool {
            layer == self.layer
        }

        fn visit(&mut self, _: usize, state: &mut [f32]) -> bool {
            state.iter_mut().for_each(|value| *value += self.by);
            self.by != 0.0
        }
    }

    fn alone(model: &Model, prompt: &[Token], hook: &mut dyn Hook, limit: usize) -> Vec<u8> {
        let mut session = Session::new(model, 1).unwrap();
        let mut answer = Vec::new();
        let mut token = session.step(prompt, hook).unwrap();
        for _ in 0..limit {
            if model.is_end(token) {
                break;
            }
            answer.extend(model.piece(token));
            token = session.step(&[token], hook).unwrap();
        }
        answer
    }

    /// Nobody is disturbed by the others, by those who sit out, or by what was asked before.
    #[test]
    #[ignore = "needs the model, see get-model.sh"]
    fn a_crowd_answers_like_everybody_alone() {
        const LIMIT: usize = 12;
        let model = Model::load(Path::new(FILE)).unwrap();
        let questions = [
            "What is the capital of France?",
            "What is the capital of Japan?",
            "Write a short poem about the sea.",
            "What is the capital of France? Answer in one word.",
            "Name three planets.",
        ];
        let prompts: Vec<_> = questions
            .map(|question| {
                model
                    .prompt("You are a helpful assistant.", question)
                    .unwrap()
            })
            .into();
        let nudges = [0.0, 0.6, 0.0, -0.4, 0.3];
        let expected: Vec<_> = (prompts.iter().zip(nudges))
            .map(|(prompt, by)| alone(&model, prompt, &mut Nudge { layer: 12, by }, LIMIT))
            .collect();
        let mut crowd = Crowd::new(&model, &prompts, LIMIT).unwrap();
        for absent in [None, Some(0), Some(2), Some(4), None] {
            let mut hooks: Vec<_> = (nudges.iter().enumerate())
                .map(|(member, &by)| (Some(member) != absent).then_some(Nudge { layer: 12, by }))
                .collect();
            let answers = crowd.answer(&mut hooks).unwrap();
            for (member, answer) in answers.iter().enumerate() {
                if Some(member) == absent {
                    assert!(answer.is_empty());
                } else {
                    let texts =
                        [answer, &expected[member]].map(|text| String::from_utf8_lossy(text));
                    assert_eq!(texts[0], texts[1], "member {member} without {absent:?}");
                }
            }
        }
    }
}
