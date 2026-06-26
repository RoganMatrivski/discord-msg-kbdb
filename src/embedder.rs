use fastembed::{TextEmbedding, TextInitOptions};

pub struct Embedder {
    model: TextEmbedding,
    pub dim: i32,
    pub model_name: String,
}

impl Embedder {
    pub fn new(options: TextInitOptions) -> eyre::Result<Self> {
        let model_name = options.model_name.to_string();
        let mut model = TextEmbedding::try_new(options).map_err(|e| eyre::eyre!(e))?;
        let dim = model
            .embed(&["probe"], None)
            .map_err(|e| eyre::eyre!(e))?
            .first()
            .ok_or_else(|| eyre::eyre!("probe embed returned empty"))?
            .len() as i32;
        Ok(Self {
            model,
            dim,
            model_name,
        })
    }

    pub fn embed_vec(&mut self, texts: Vec<String>) -> eyre::Result<Vec<Vec<f32>>> {
        let texts_len = texts.len();
        self.model
            .embed(texts, Some(texts_len))
            .map_err(|e| eyre::eyre!(e))
    }

    pub fn embed(&mut self, text: String) -> eyre::Result<Vec<f32>> {
        self.model
            .embed(&[text], None)
            .map_err(|e| eyre::eyre!(e))
            .and_then(|x| {
                x.first()
                    .ok_or_else(|| eyre::eyre!("empty embedding result"))
                    .cloned()
            })
    }
}
