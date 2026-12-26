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
        Ok(tokens)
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
    /// Only set while `llama_decode` runs.
    hook: Option<*mut dyn Hook>,
    /// Row of the newest token within the current batch.
    row: usize,
    state: Vec<f32>,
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
        let mut tap = Box::new(Tap {
            hook: None,
            row: 0,
            state: vec![0.0; model.width()],
        });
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
        self.tap.row = last;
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
            self.tap.hook = Some(std::mem::transmute::<
                *mut dyn Hook,
                *mut (dyn Hook + 'static),
            >(ptr::from_mut(hook)));
            let status = sys::llama_decode(self.raw, self.batch);
            self.tap.hook = None;
            ensure!(status == 0, "llama.cpp failed with status {status}");
            self.position += tokens.len() as i32;

            let vocab = sys::llama_vocab_n_tokens(sys::llama_model_get_vocab(self.model.raw));
            let logits = sys::llama_get_logits_ith(self.raw, last as i32);
            let logits = std::slice::from_raw_parts(logits, vocab as usize);
            let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
            Ok(best.context("empty vocabulary")? as Token)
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
        let Some(hook) = tap.hook else { return !ask };
        let hook = &mut *hook;
        let name = CStr::from_ptr((*tensor).name.as_ptr()).to_bytes();
        let layer = name
            .strip_prefix(b"l_out-")
            .and_then(|number| std::str::from_utf8(number).ok()?.parse::<usize>().ok());
        let Some(layer) = layer.filter(|&layer| hook.wants(layer)) else {
            return !ask;
        };
        if ask {
            return true;
        }
        let bytes = size_of_val(tap.state.as_slice());
        // The last layer only keeps the rows that need logits.
        let row = tap.row.min((*tensor).ne[1] as usize - 1);
        let offset = row * (*tensor).nb[1];
        sys::ggml_backend_tensor_get(tensor, tap.state.as_mut_ptr().cast(), offset, bytes);
        if hook.visit(layer, &mut tap.state) {
            sys::ggml_backend_tensor_set(tensor, tap.state.as_ptr().cast(), offset, bytes);
        }
        true
    }
}
