use fastembed::{RerankInitOptions, TextRerank};
use itertools::Itertools;

pub struct Reranker {
    model: TextRerank,
    pub model_name: String,
}

impl Reranker {
    pub fn new(options: RerankInitOptions) -> eyre::Result<Self> {
        let model_name = options.model_name.to_string();
        let model = TextRerank::try_new(options).map_err(|e| eyre::eyre!(e))?;
        Ok(Self { model, model_name })
    }

    pub fn rerank<Q, D>(
        &mut self,
        query: Q,
        documents: impl AsRef<[D]>,
    ) -> eyre::Result<Vec<(f32, usize)>>
    where
        Q: AsRef<str> + Send + Sync,
        D: AsRef<str> + Send + Sync,
    {
        let docs: Vec<&str> = documents.as_ref().iter().map(AsRef::as_ref).collect();

        let results = self
            .model
            .rerank(query.as_ref(), &docs, false, Some(docs.len()))
            .map_err(|e| eyre::eyre!(e))?;

        Ok(results.into_iter().map(|x| (x.score, x.index)).collect())
    }
}
