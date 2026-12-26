//! Model choice for the UI: "quality" (1024 input) and, when its file exists, "fast" (512).
//!
//! Only one model is resident at a time: a 6 GB laptop GPU or the 8 GB of a small machine
//! cannot hold both. Switching drops the current engine first, then loads the other one
//! (a few seconds); a request still running keeps its own `Arc` until it finishes.

use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use matteforge_core::{Engine, EngineConfig};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct ModelChoice {
    pub id: String,
    pub label: String,
    #[serde(skip)]
    pub path: PathBuf,
}

pub struct Models {
    base: EngineConfig,
    choices: Vec<ModelChoice>,
    current: Mutex<Option<(String, Arc<Engine>)>>,
}

impl Models {
    /// `choices[0]` is the default. Loads nothing yet; call [`Models::get`] (blocking).
    pub fn new(base: EngineConfig, choices: Vec<ModelChoice>) -> Self {
        assert!(!choices.is_empty(), "at least one model");
        Self {
            base,
            choices,
            current: Mutex::new(None),
        }
    }

    pub fn choices(&self) -> &[ModelChoice] {
        &self.choices
    }

    pub fn default_id(&self) -> &str {
        &self.choices[0].id
    }

    /// The loaded model, if any, without loading anything.
    pub fn current(&self) -> Option<(String, Arc<Engine>)> {
        self.current
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Engine for `id` (default model when `None`), loading it if another one is resident.
    /// Blocking: call from `spawn_blocking`. Unknown ids are an error message for a 400.
    pub fn get(&self, id: Option<&str>) -> Result<Arc<Engine>, String> {
        let id = id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(self.default_id());
        let Some(choice) = self.choices.iter().find(|c| c.id == id) else {
            let known: Vec<&str> = self.choices.iter().map(|c| c.id.as_str()).collect();
            return Err(format!(
                "mô hình không hợp lệ: {id} (có: {})",
                known.join(", ")
            ));
        };
        let mut current = self.current.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((loaded, engine)) = current.as_ref()
            && loaded == id
        {
            return Ok(engine.clone());
        }
        // free the old model before loading the new one
        *current = None;
        tracing::info!(model = %choice.id, path = %choice.path.display(), "đổi mô hình");
        let engine = Arc::new(Engine::new(EngineConfig {
            model_path: choice.path.clone(),
            ..self.base.clone()
        }));
        *current = Some((id.to_string(), engine.clone()));
        Ok(engine)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models() -> Models {
        let choice = |id: &str| ModelChoice {
            id: id.into(),
            label: id.into(),
            path: format!("missing-{id}.onnx").into(),
        };
        Models::new(
            EngineConfig::default(),
            vec![choice("quality"), choice("fast")],
        )
    }

    #[test]
    fn default_and_switching() {
        let m = models();
        assert!(m.current().is_none());
        let a = m.get(None).unwrap();
        assert_eq!(m.current().unwrap().0, "quality");
        assert!(
            Arc::ptr_eq(&a, &m.get(Some("quality")).unwrap()),
            "same model is reused"
        );
        m.get(Some("fast")).unwrap();
        assert_eq!(m.current().unwrap().0, "fast");
        let err = m.get(Some("nope")).err().expect("unknown id is refused");
        assert!(err.contains("quality, fast"), "{err}");
    }
}
