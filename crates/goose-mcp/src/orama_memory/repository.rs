use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use oramacore_fields::embedding::{
    DeletionThreshold as EmbDeletionThreshold, DistanceMetric, EmbeddingConfig, EmbeddingIndexer,
    EmbeddingStorage, SegmentConfig,
};
use oramacore_fields::string::{
    BM25Scorer, IndexedValue as StringIndexedValue, SearchParams, StringStorage, TermData,
    Threshold as StringThreshold,
};
use oramacore_fields::string_filter::{
    IndexedValue as FilterValue, StringFilterStorage, Threshold as FilterThreshold,
};

use oramacore_lite::embeddings::EMBEDDING_DIMENSIONS;
use oramacore_lite::index::tokenize;

use zebo::Zebo;

const PAGE_SIZE: u64 = 4096;
const MIN_SIMILARITY: f32 = 0.3;
const ZEBO_DIR: &str = "zebo";
const FIELDS_DIR: &str = "fields";

const ZERO: &[u8] = b"\0";

type ZeboStore = Zebo<100_000, PAGE_SIZE, u64>;

struct ZeboDocument<'s> {
    id: std::borrow::Cow<'s, str>,
    content: std::borrow::Cow<'s, str>,
}

impl<'s> ZeboDocument<'s> {
    fn new(id: std::borrow::Cow<'s, str>, content: std::borrow::Cow<'s, str>) -> Self {
        Self { id, content }
    }
}

impl zebo::Document for ZeboDocument<'_> {
    fn as_bytes(&self, v: &mut Vec<u8>) {
        v.extend(self.id.as_bytes());
        v.extend(ZERO);
        v.extend(self.content.as_bytes());
    }

    fn len(&self) -> usize {
        self.id.len() + ZERO.len() + self.content.len()
    }
}

pub struct MemoryRepository {
    content_index: StringStorage,
    embedding_index: EmbeddingStorage,
    tags_filter: StringFilterStorage,
    zebo: ZeboStore,
    documents: HashMap<u64, super::types::MemoryDocument>,
    next_internal_id: u64,
    id_to_internal: HashMap<String, u64>,
    pending_ops: usize,
    collection_root: PathBuf,
}

impl MemoryRepository {
    /// Create a new repository or load an existing one from the given path.
    pub fn new(collection_root: &Path) -> anyhow::Result<Self> {
        let fields_root = collection_root.join(FIELDS_DIR);
        fs::create_dir_all(&fields_root)?;

        let zebo_dir = collection_root.join(ZEBO_DIR);
        fs::create_dir_all(&zebo_dir)?;

        let content_index =
            StringStorage::new(fields_root.join("content"), StringThreshold::default())
                .map_err(|e| anyhow::anyhow!("{}", e))?;

        let emb_config = EmbeddingConfig::new(EMBEDDING_DIMENSIONS, DistanceMetric::Cosine)?;
        let embedding_index = EmbeddingStorage::new(
            fields_root.join("embeddings"),
            emb_config,
            SegmentConfig {
                deletion_threshold: EmbDeletionThreshold::default(),
                ..Default::default()
            },
        )?;

        let tags_filter = StringFilterStorage::new(
            fields_root.join("filter_tags"),
            FilterThreshold::default(),
        )?;

        let zebo =
            ZeboStore::try_new(&zebo_dir).map_err(|e| anyhow::anyhow!("zebo init: {}", e))?;

        // Load existing documents from Zebo if present
        let mut documents: HashMap<u64, super::types::MemoryDocument> = HashMap::new();
        let mut id_to_internal: HashMap<String, u64> = HashMap::new();
        let mut next_internal_id: u64 = 1;

        let all_docs = zebo
            .get_all_documents()
            .map_err(|e| anyhow::anyhow!("zebo read: {}", e))?;
        for result in all_docs {
            let (doc_id, bytes) =
                result.map_err(|e| anyhow::anyhow!("zebo doc read: {}", e))?;
            // ZeboDocument format: id_string \0 json_content
            let json_part = match bytes.iter().position(|&b| b == 0) {
                Some(pos) => &bytes[pos + 1..],
                None => &bytes,
            };
            if let Ok(doc) = serde_json::from_slice::<super::types::MemoryDocument>(json_part) {
                next_internal_id = next_internal_id.max(doc_id.saturating_add(1));
                id_to_internal.insert(doc.id.clone(), doc_id);
                documents.insert(doc_id, doc);
            }
        }

        // Detect if indexes need rebuilding: documents loaded from Zebo but indexes are empty
        let needs_rebuild = !documents.is_empty()
            && content_index.current_version_number() == 0;

        if needs_rebuild {
            tracing::info!(
                "Rebuilding search indexes for {} documents in {}",
                documents.len(),
                collection_root.display()
            );

            // Rebuild BM25 content index
            for (&internal_id, doc) in &documents {
                let tokens = tokenize(&doc.content);
                if !tokens.is_empty() {
                    let indexed_value = build_indexed_value_from_tokens(&tokens);
                    content_index.insert(internal_id, indexed_value);
                }
            }

            // Rebuild embedding index
            for (&internal_id, doc) in &documents {
                match oramacore_lite::embeddings::embed_single(&doc.content) {
                    Ok(embedding) => {
                        if embedding.len() == EMBEDDING_DIMENSIONS
                            && embedding.iter().any(|&v| v != 0.0)
                        {
                            if let Some(value) =
                                EmbeddingIndexer::new(EMBEDDING_DIMENSIONS).index_vec(&embedding)
                            {
                                embedding_index.insert(internal_id, value);
                            }
                        }
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Failed to regenerate embedding for doc {}: {}",
                            doc.id, e
                        );
                    }
                }
            }

            // Rebuild tag filter index
            for (&internal_id, doc) in &documents {
                for tag in &doc.tags {
                    tags_filter.insert(&FilterValue::Plain(tag.clone()), internal_id);
                }
            }

            // Persist rebuilt indexes to disk
            let rebuild_version = 1u64;
            content_index.compact(rebuild_version)?;
            embedding_index.compact(rebuild_version)?;
            tags_filter.compact(rebuild_version)?;
            content_index.cleanup();
            embedding_index.cleanup();
            tags_filter.cleanup();

            tracing::info!("Index rebuild complete for {}", collection_root.display());
        }

        Ok(Self {
            content_index,
            embedding_index,
            tags_filter,
            zebo,
            documents,
            next_internal_id,
            id_to_internal,
            pending_ops: 0,
            collection_root: collection_root.to_path_buf(),
        })
    }

    /// Insert a memory document with its precomputed embedding. Returns the internal ID.
    pub fn insert(&mut self, doc: &super::types::MemoryDocument, embedding: &[f32]) -> anyhow::Result<u64> {
        let internal_id = self.next_internal_id;
        self.next_internal_id += 1;
        self.pending_ops += 1;

        // BM25 index: tokenize content and build indexed value
        let tokens = tokenize(&doc.content);
        if !tokens.is_empty() {
            let indexed_value = build_indexed_value_from_tokens(&tokens);
            self.content_index.insert(internal_id, indexed_value);
        }

        // Vector index: insert embedding if valid
        if embedding.len() == EMBEDDING_DIMENSIONS && embedding.iter().any(|&v| v != 0.0) {
            if let Some(value) = EmbeddingIndexer::new(EMBEDDING_DIMENSIONS).index_vec(embedding) {
                self.embedding_index.insert(internal_id, value);
            }
        }

        // Tag filter: insert each tag
        for tag in &doc.tags {
            self.tags_filter
                .insert(&FilterValue::Plain(tag.clone()), internal_id);
        }

        // Zebo: persist document as JSON
        let json = serde_json::to_string(doc)
            .map_err(|e| anyhow::anyhow!("json encode failed: {}", e))?;
        let zebo_doc = ZeboDocument::new(
            std::borrow::Cow::Owned(internal_id.to_string()),
            std::borrow::Cow::Owned(json),
        );
        self.zebo
            .reserve_space_for(&[(internal_id, zebo_doc)])
            .map_err(|e| anyhow::anyhow!("zebo reserve failed: {}", e))?
            .write_all()
            .map_err(|e| anyhow::anyhow!("zebo write failed: {}", e))?;

        // In-memory maps
        self.id_to_internal.insert(doc.id.clone(), internal_id);
        self.documents.insert(internal_id, doc.clone());

        Ok(internal_id)
    }

    /// BM25 full-text search over memory content. Returns (internal_id, score) pairs.
    pub fn search_fulltext(&self, tokens: &[String], limit: usize) -> Vec<(u64, f64)> {
        if tokens.is_empty() {
            return Vec::new();
        }

        let mut scorer = BM25Scorer::new();
        let params = SearchParams {
            tokens,
            boost: 1.0,
            tolerance: Some(1),
            ..Default::default()
        };
        let _ = self.content_index.search(&params, &mut scorer);

        scorer
            .into_search_result_top_k(limit)
            .docs
            .into_iter()
            .map(|d| (d.doc_id, d.score as f64))
            .collect()
    }

    /// Vector similarity search over memory embeddings. Returns (internal_id, similarity) pairs.
    pub fn search_vector(&self, query_embedding: &[f32], limit: usize) -> Vec<(u64, f32)> {
        if query_embedding.len() != EMBEDDING_DIMENSIONS {
            return Vec::new();
        }

        let raw = self.embedding_index.search(query_embedding, limit, None);
        let Ok(raw) = raw else {
            return Vec::new();
        };

        raw.into_iter()
            .filter_map(|(doc_id, distance)| {
                let similarity = (1.0 - distance).clamp(0.0, 1.0);
                if similarity >= MIN_SIMILARITY {
                    Some((doc_id, similarity))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Get a document by its internal ID.
    pub fn get_document(&self, internal_id: u64) -> Option<&super::types::MemoryDocument> {
        self.documents.get(&internal_id)
    }

    /// Persist indexes to disk. Always compacts all three indexes.
    pub fn save(&mut self) -> anyhow::Result<()> {
        let version = self.max_storage_version().saturating_add(1);
        self.content_index.compact(version)?;
        self.embedding_index.compact(version)?;
        self.tags_filter.compact(version)?;
        self.content_index.cleanup();
        self.embedding_index.cleanup();
        self.tags_filter.cleanup();
        self.pending_ops = 0;
        Ok(())
    }

    /// Number of documents in this repository.
    pub fn document_count(&self) -> usize {
        self.documents.len()
    }

    fn max_storage_version(&self) -> u64 {
        self.content_index
            .current_version_number()
            .max(self.embedding_index.current_version_number())
            .max(self.tags_filter.current_version_number())
    }
}

fn build_indexed_value_from_tokens(tokens: &[String]) -> StringIndexedValue {
    let mut positions: HashMap<String, Vec<u32>> = HashMap::new();

    for (pos, token) in tokens.iter().enumerate() {
        positions.entry(token.clone()).or_default().push(pos as u32);
    }

    let terms: HashMap<String, TermData> = positions
        .into_iter()
        .map(|(token, exact_positions)| (token, TermData::new(exact_positions, vec![])))
        .collect();

    let field_length = std::cmp::min(tokens.len(), (u16::MAX - 1) as usize) as u16;
    StringIndexedValue::new(field_length, terms)
}
