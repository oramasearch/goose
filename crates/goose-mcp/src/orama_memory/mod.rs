pub mod repository;
pub mod types;

use etcetera::{choose_app_strategy, AppStrategy};
use indoc::formatdoc;
use rmcp::{
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{
        CallToolResult, Content, ErrorCode, ErrorData, Implementation, Meta, ServerCapabilities,
        ServerInfo,
    },
    service::RequestContext,
    tool, tool_handler, tool_router, RoleServer, ServerHandler,
};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::RwLock;

// RRF fusion constants
const RRF_K: f64 = 60.0;
const BM25_WEIGHT: f64 = 0.5;
const VECTOR_WEIGHT: f64 = 0.5;
const RELEVANCE_THRESHOLD: f64 = 0.1; // 10% of best score

const WORKING_DIR_HEADER: &str = "agent-working-dir";

fn extract_working_dir_from_meta(meta: &Meta) -> Option<PathBuf> {
    meta.0
        .get(WORKING_DIR_HEADER)
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// MCP server for semantic memory storage and retrieval.
///
/// Replaces the file-based MemoryServer with oramacore_lite-powered
/// BM25 + vector hybrid search. Manages global and per-project
/// memory collections with lazy initialization.
#[derive(Clone)]
pub struct OramaMemoryServer {
    tool_router: ToolRouter<Self>,
    instructions: String,
    global_repo: Arc<RwLock<Option<repository::MemoryRepository>>>,
    project_repos: Arc<RwLock<HashMap<String, repository::MemoryRepository>>>,
    memory_base_dir: PathBuf,
}

impl OramaMemoryServer {
    /// Create a new server instance. Must be fast -- called by builtin! macro
    /// during static BUILTIN_EXTENSIONS initialization.
    pub fn new() -> Self {
        let memory_base_dir = choose_app_strategy(crate::APP_STRATEGY.clone())
            .map(|strategy| strategy.in_data_dir("memory"))
            .unwrap_or_else(|_| PathBuf::from("memory"));

        Self {
            tool_router: Self::tool_router(),
            instructions: Self::build_instructions(),
            global_repo: Arc::new(RwLock::new(None)),
            project_repos: Arc::new(RwLock::new(HashMap::new())),
            memory_base_dir,
        }
    }

    /// Generate a deterministic collection name from a working directory path.
    /// Uses SHA256 hash truncated to 12 hex characters.
    fn project_collection_name(working_dir: &Path) -> String {
        let mut hasher = Sha256::new();
        hasher.update(working_dir.to_string_lossy().as_bytes());
        let hash = format!("{:x}", hasher.finalize());
        format!("goose-memory-{}", &hash[..12])
    }

    /// Ensure the global repository is initialized. Creates it on first use.
    async fn ensure_global_repo(
        &self,
    ) -> Result<tokio::sync::RwLockWriteGuard<'_, Option<repository::MemoryRepository>>, ErrorData>
    {
        let mut guard = self.global_repo.write().await;
        if guard.is_none() {
            let path = self.memory_base_dir.join("goose-memory-global");
            *guard = Some(
                repository::MemoryRepository::new(&path).map_err(|e| {
                    ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None)
                })?,
            );
        }
        Ok(guard)
    }

    /// Ensure a project-specific repository is initialized. Returns the collection name.
    async fn ensure_project_repo(&self, working_dir: &Path) -> Result<String, ErrorData> {
        let collection_name = Self::project_collection_name(working_dir);
        let mut repos = self.project_repos.write().await;
        if !repos.contains_key(&collection_name) {
            let path = self.memory_base_dir.join(&collection_name);
            let repo = repository::MemoryRepository::new(&path).map_err(|e| {
                ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None)
            })?;
            repos.insert(collection_name.clone(), repo);
        }
        Ok(collection_name)
    }

    fn build_instructions() -> String {
        formatdoc! {"
            Semantic memory storage and retrieval across sessions. Memories persist \
            to disk and are searchable by meaning, not just keywords. Use these tools \
            to build a knowledge base that makes you smarter over time.

            ## Available Tools

            ### store_memory
            Store important information for future retrieval.
            - **content** (required): The information to remember. Be specific and self-contained \
              -- the memory should make sense without conversation context.
            - **tags** (optional): Descriptive lowercase tags for categorization. \
              Examples: [\"rust\", \"error-handling\"], [\"architecture\", \"database\"], \
              [\"preference\", \"formatting\"].
            - **importance** (required, 1-5): How critical this memory is.
              - 1: Trivial, nice-to-have
              - 2: Minor, somewhat useful
              - 3: Standard, generally useful (use as default)
              - 4: Important, high value
              - 5: Critical, must not lose (key decisions, critical fixes)
            - **scope** (optional, default \"project\"): Where to store the memory.
              - \"project\": Project-specific information (architecture, conventions, file patterns, \
                local decisions). Only searchable when working in the same project.
              - \"global\": Cross-project knowledge (user preferences, general tool usage, \
                universal patterns). Searchable from any project.
            - **source** (optional): Context about where this memory came from (e.g., file path, \
              conversation topic).

            ### search_memories
            Search stored memories by natural language query.
            - **query** (required): Describe what you are looking for in natural language. \
              The search uses both keyword matching and semantic similarity.
            - **scope** (optional, default \"both\"): Where to search.
              - \"project\": Current project memories only
              - \"global\": Global memories only
              - \"both\": Search both and return merged results ranked by relevance
            - **limit** (optional, default 10): Maximum number of results to return.

            ## When to Store Memories

            Store a memory when:
            - The user explicitly asks you to remember something
            - An important decision is made with rationale worth preserving
            - An error is resolved and the fix should be remembered for next time
            - The user states a preference or workflow choice
            - You discover project facts worth retaining (file locations, API patterns, \
              architecture decisions, naming conventions)
            - A non-obvious solution is found after debugging

            ## When to Search Memories

            Search memories when:
            - Starting a new task -- check for prior knowledge about the topic
            - Encountering an error that might have been solved before
            - The user asks \"do you remember...\" or references past interactions
            - Making a decision that might conflict with a previous one
            - Working with a codebase or tool you have used before

            ## Best Practices

            - Write memory content that is self-contained. Include the \"what\" and \"why\", \
              not just a pointer to a conversation.
            - Use project scope for most memories. Only use global for truly cross-project knowledge.
            - Default to importance 3 unless the information is clearly trivial (1-2) or critical (4-5).
            - Tag consistently: use technology names, domain areas, and memory types \
              (e.g., [\"rust\", \"async\"], [\"preference\", \"code-style\"], [\"fix\", \"build-error\"]).
            - Search before storing to avoid duplicating existing memories.
        "}
    }
}

/// Reciprocal Rank Fusion: merge BM25 and vector search results into a single ranked list.
fn reciprocal_rank_fusion(
    bm25_results: &[(u64, f64)],
    vector_results: &[(u64, f32)],
    limit: usize,
) -> Vec<(u64, f64)> {
    let mut scores: HashMap<u64, f64> = HashMap::new();
    for (rank, (doc_id, _)) in bm25_results.iter().enumerate() {
        *scores.entry(*doc_id).or_insert(0.0) += BM25_WEIGHT / (RRF_K + rank as f64 + 1.0);
    }
    for (rank, (doc_id, _)) in vector_results.iter().enumerate() {
        *scores.entry(*doc_id).or_insert(0.0) += VECTOR_WEIGHT / (RRF_K + rank as f64 + 1.0);
    }
    let mut results: Vec<_> = scores.into_iter().collect();
    results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    results.truncate(limit);
    results
}

/// Importance weighting: amplifies scores for high-importance memories.
/// importance 1 -> 0.7x, importance 3 -> 0.9x, importance 5 -> 1.1x
fn importance_weight(importance: u8) -> f64 {
    0.6 + (importance as f64) * 0.1
}

/// Search a single repository using hybrid BM25+vector search with RRF fusion,
/// importance weighting, score normalization, and relevance threshold.
fn search_single_repo(
    repo: &repository::MemoryRepository,
    tokens: &[String],
    query_embedding: &[f32],
    limit: usize,
    scope_label: &str,
) -> Vec<types::SearchResult> {
    let bm25_results = repo.search_fulltext(tokens, limit);
    let vector_results = repo.search_vector(query_embedding, limit);

    // If both searches returned nothing, skip fusion
    if bm25_results.is_empty() && vector_results.is_empty() {
        return Vec::new();
    }

    let fused = reciprocal_rank_fusion(&bm25_results, &vector_results, limit);

    // Apply importance weighting
    let weighted: Vec<(u64, f64)> = fused
        .into_iter()
        .filter_map(|(doc_id, rrf_score)| {
            repo.get_document(doc_id).map(|doc| {
                let weighted_score = rrf_score * importance_weight(doc.importance);
                (doc_id, weighted_score)
            })
        })
        .collect();

    if weighted.is_empty() {
        return Vec::new();
    }

    // Normalize scores to [0, 1]
    let max_score = weighted
        .iter()
        .map(|(_, s)| *s)
        .fold(f64::NEG_INFINITY, f64::max);

    if max_score <= 0.0 {
        return Vec::new();
    }

    let mut results: Vec<types::SearchResult> = weighted
        .into_iter()
        .filter_map(|(doc_id, score)| {
            let normalized = score / max_score;
            // Apply relevance threshold
            if normalized < RELEVANCE_THRESHOLD {
                return None;
            }
            repo.get_document(doc_id).map(|doc| types::SearchResult {
                id: doc.id.clone(),
                content: doc.content.clone(),
                relevance_score: normalized,
                importance: doc.importance,
                tags: doc.tags.clone(),
                timestamp: doc.timestamp.clone(),
                memory_type: doc.memory_type.clone(),
                scope: scope_label.to_string(),
            })
        })
        .collect();

    results.sort_by(|a, b| {
        b.relevance_score
            .partial_cmp(&a.relevance_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    results.truncate(limit);
    results
}

/// Merge results from global and project scopes into a single ranked list.
fn merge_results(
    global_results: Vec<types::SearchResult>,
    project_results: Vec<types::SearchResult>,
    limit: usize,
) -> Vec<types::SearchResult> {
    let mut merged = global_results;
    merged.extend(project_results);
    merged.sort_by(|a, b| {
        b.relevance_score
            .partial_cmp(&a.relevance_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    merged.truncate(limit);
    merged
}

impl Default for OramaMemoryServer {
    fn default() -> Self {
        Self::new()
    }
}

#[tool_router(router = tool_router)]
impl OramaMemoryServer {
    #[tool(
        name = "store_memory",
        description = "Store a memory for future retrieval. Use this to save important information, decisions, preferences, error fixes, or any knowledge the agent should remember across sessions."
    )]
    async fn store_memory(
        &self,
        params: Parameters<types::StoreMemoryParams>,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, ErrorData> {
        let params = params.0;
        let importance = params.importance.clamp(1, 5);

        let working_dir = extract_working_dir_from_meta(&context.meta);

        // Project scope requires a working directory
        if params.scope == "project" && working_dir.is_none() {
            return Err(ErrorData::new(
                ErrorCode::INVALID_PARAMS,
                "Cannot store project-scoped memory: no working directory detected".to_string(),
                None,
            ));
        }

        // Build project context based on scope
        let project_context = match params.scope.as_str() {
            "global" => "global".to_string(),
            _ => working_dir
                .as_ref()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|| "global".to_string()),
        };

        let doc = types::MemoryDocument::new(
            params.content.clone(),
            "explicit".to_string(),
            "manual".to_string(),
            params.source.clone(),
            params.tags.clone(),
            project_context,
            importance,
        );

        // Generate embedding via spawn_blocking (CPU-intensive, must not block async runtime).
        // CRITICAL: compute embedding BEFORE acquiring any write lock.
        let content_for_embed = params.content.clone();
        let embedding = tokio::task::spawn_blocking(move || {
            oramacore_lite::embeddings::embed_single(&content_for_embed)
        })
        .await
        .map_err(|e| {
            ErrorData::new(
                ErrorCode::INTERNAL_ERROR,
                format!("Embedding task failed: {}", e),
                None,
            )
        })?
        .map_err(|e| {
            ErrorData::new(
                ErrorCode::INTERNAL_ERROR,
                format!("Embedding generation failed: {}", e),
                None,
            )
        })?;

        // Store in the correct repository based on scope, persist immediately
        let (doc_id, count) = if params.scope == "global" {
            let mut guard = self.ensure_global_repo().await?;
            let repo = guard.as_mut().unwrap();
            repo.insert(&doc, &embedding);
            repo.save(false).map_err(|e| {
                ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None)
            })?;
            (doc.id.clone(), repo.document_count())
        } else {
            let collection_name =
                self.ensure_project_repo(working_dir.as_ref().unwrap()).await?;
            let mut repos = self.project_repos.write().await;
            let repo = repos.get_mut(&collection_name).unwrap();
            repo.insert(&doc, &embedding);
            repo.save(false).map_err(|e| {
                ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None)
            })?;
            (doc.id.clone(), repo.document_count())
        };

        let scope_label = if params.scope == "global" {
            "globally"
        } else {
            "for this project"
        };

        Ok(CallToolResult::success(vec![Content::text(format!(
            "Memory stored {} (id: {}). {} memories in collection.",
            scope_label, doc_id, count
        ))]))
    }

    #[tool(
        name = "search_memories",
        description = "Search stored memories using semantic search. Returns ranked results matching your natural language query. Use this to recall decisions, preferences, error fixes, and any previously stored knowledge."
    )]
    async fn search_memories(
        &self,
        params: Parameters<types::SearchMemoriesParams>,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, ErrorData> {
        let params = params.0;
        let limit = if params.limit == 0 { 10 } else { params.limit };

        // Validate query
        if params.query.trim().is_empty() {
            return Err(ErrorData::new(
                ErrorCode::INVALID_PARAMS,
                "Search query cannot be empty".to_string(),
                None,
            ));
        }

        let working_dir = extract_working_dir_from_meta(&context.meta);

        // Determine effective scope: fall back to "global" if project scope requested without working dir
        let effective_scope = match params.scope.as_str() {
            "project" | "both" if working_dir.is_none() => "global",
            other => other,
        };

        // Tokenize query and generate embedding BEFORE acquiring any locks
        let query_tokens = oramacore_lite::index::tokenize(&params.query);

        let query_for_embed = params.query.clone();
        let query_embedding = tokio::task::spawn_blocking(move || {
            oramacore_lite::embeddings::embed_single(&query_for_embed)
        })
        .await
        .map_err(|e| {
            ErrorData::new(
                ErrorCode::INTERNAL_ERROR,
                format!("Embedding task failed: {}", e),
                None,
            )
        })?
        .map_err(|e| {
            ErrorData::new(
                ErrorCode::INTERNAL_ERROR,
                format!("Query embedding failed: {}", e),
                None,
            )
        })?;

        // Search appropriate collections based on scope
        let mut global_results = Vec::new();
        let mut project_results = Vec::new();
        let mut any_repo_exists = false;

        // Search global repo if scope includes it
        if effective_scope == "global" || effective_scope == "both" {
            let guard = self.global_repo.read().await;
            if let Some(repo) = guard.as_ref() {
                any_repo_exists = true;
                global_results =
                    search_single_repo(repo, &query_tokens, &query_embedding, limit, "global");
            }
        }

        // Search project repo if scope includes it
        if effective_scope == "project" || effective_scope == "both" {
            if let Some(ref wd) = working_dir {
                let collection_name = Self::project_collection_name(wd);
                let repos = self.project_repos.read().await;
                if let Some(repo) = repos.get(&collection_name) {
                    any_repo_exists = true;
                    project_results = search_single_repo(
                        repo,
                        &query_tokens,
                        &query_embedding,
                        limit,
                        "project",
                    );
                }
            }
        }

        // Handle empty results
        if !any_repo_exists {
            return Ok(CallToolResult::success(vec![Content::text(
                "No memories found. Use store_memory to save information for future retrieval.",
            )]));
        }

        let results = match effective_scope {
            "global" => global_results,
            "project" => project_results,
            _ => merge_results(global_results, project_results, limit),
        };

        if results.is_empty() {
            return Ok(CallToolResult::success(vec![Content::text(
                "No relevant memories found for this query.",
            )]));
        }

        let json = serde_json::to_string_pretty(&results)
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;
        Ok(CallToolResult::success(vec![Content::text(json)]))
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for OramaMemoryServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo {
            server_info: Implementation {
                name: "goose-memory".to_string(),
                version: env!("CARGO_PKG_VERSION").to_owned(),
                title: None,
                description: None,
                icons: None,
                website_url: None,
            },
            capabilities: ServerCapabilities::builder().enable_tools().build(),
            instructions: Some(self.instructions.clone()),
            ..Default::default()
        }
    }
}
