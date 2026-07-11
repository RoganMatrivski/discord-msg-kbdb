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
        let embeddings = self
            .model
            .embed(texts, Some(texts_len))
            .map_err(|e| eyre::eyre!(e))?;

        Ok(embeddings
            .into_iter()
            .map(|vec| self.normalize(vec))
            .collect())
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
            .map(|v| self.normalize(v))
    }

    fn normalize(&self, vec: Vec<f32>) -> Vec<f32> {
        let norm = (vec.iter().map(|&x| x * x).sum::<f32>()).sqrt();
        if norm > 0.0 {
            vec.iter().map(|&x| x / norm).collect()
        } else {
            vec
        }
    }
}
