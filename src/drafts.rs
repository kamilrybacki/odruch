//! Long work in steps, each of which stays on disk until everything is done. So a search or an exam that
//! was interrupted goes on where it was.

use std::fs::{self, File};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::Serialize;
use serde::de::DeserializeOwned;

pub struct Drafts {
    folder: PathBuf,
}

impl Drafts {
    /// `about`: what the steps depend on, besides the program itself. Whatever another program or another
    /// question has left behind is not used.
    pub fn new(directory: &Path, about: &impl Hash) -> Result<Self> {
        let mut hasher = DefaultHasher::new();
        fs::read(std::env::current_exe()?)?.hash(&mut hasher);
        about.hash(&mut hasher);
        let name = format!("{:016x}", hasher.finish());
        Ok(Self {
            folder: directory.join("unfinished").join(name),
        })
    }

    /// Takes a step, unless it has been taken before.
    pub fn once<T: Serialize + DeserializeOwned>(
        &self,
        name: &str,
        step: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let path = self.folder.join(name);
        let known = fs::read(&path).ok();
        if let Some(known) = known.and_then(|bytes| postcard::from_bytes(&bytes).ok()) {
            return Ok(known);
        }
        let result = step()?;
        fs::create_dir_all(&self.folder)?;
        // Under another name first, so that half a file is never taken for a whole one.
        let half = self.folder.join("half");
        let mut file = File::create(&half)?;
        file.write_all(&postcard::to_stdvec(&result)?)?;
        file.sync_all()?;
        fs::rename(half, path)?;
        Ok(result)
    }

    /// Everything is done, and nobody needs the steps anymore.
    pub fn throw_away(self) -> Result<()> {
        if self.folder.exists() {
            fs::remove_dir_all(&self.folder)?;
        }
        // Only if it's empty. Something else may still be going on.
        self.folder.parent().map(fs::remove_dir);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_is_taken_once_and_only_for_the_same_question() -> Result<()> {
        let directory = std::env::temp_dir().join(format!("odruch-{}", std::process::id()));
        let fail = || -> Result<u32> { anyhow::bail!("again") };
        assert!(Drafts::new(&directory, &1)?.once("a", fail).is_err());
        assert_eq!(Drafts::new(&directory, &1)?.once("a", || Ok(7_u32))?, 7);
        assert_eq!(Drafts::new(&directory, &1)?.once("a", fail)?, 7);
        assert!(Drafts::new(&directory, &1)?.once("b", fail).is_err());
        assert!(Drafts::new(&directory, &2)?.once("a", fail).is_err());
        Drafts::new(&directory, &1)?.throw_away()?;
        assert!(!directory.join("unfinished").exists());
        Ok(fs::remove_dir(directory)?)
    }
}
