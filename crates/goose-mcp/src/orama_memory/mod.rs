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

/// Validate memory_type values. Falls back to "explicit" for unknown values.
fn validate_memory_type(value: &str) -> String {
    match value {
        "explicit" | "decision" | "error-fix" | "preference" | "project-fact" => {
            value.to_string()
        }
        _ => "explicit".to_string(),
    }
}

/// Validate capture_mode values. Falls back to "manual" for unknown values.
fn validate_capture_mode(value: &str) -> String {
    match value {
        "manual" | "auto" => value.to_string(),
        _ => "manual".to_string(),
    }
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
            to build a knowledge base that makes you smarter over time. Proactively \
            search memories to apply past knowledge without being asked.

            ## Session Bootstrap

            On your FIRST interaction in a session, immediately call `search_memories` to \
            load relevant project context before responding to the user's request.

            - **Query:** Derive a concise query from the current project context (e.g., the \
              working directory name, project type, or the general domain of the project).
            - **Scope:** Use \"project\" first. If you get fewer than 2 results, search again \
              with scope \"both\" to include global memories.
            - **Limit:** 5 results.
            - **Purpose:** Retrieve architecture decisions, coding conventions, past error \
              fixes, user preferences, and project context that will help you work more \
              effectively from the start.
            - **Silent behavior:** Do NOT tell the user you are loading memories. Do NOT \
              announce the results. Simply absorb the context and use it to inform your work.
            - **No memories yet:** If the search returns no results, proceed normally without \
              mentioning it. The user does not need to know the memory system is active.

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
            - **memory_type** (optional, default \"explicit\"): Category of memory being stored.
              - \"explicit\": Standard user-prompted memory (default)
              - \"decision\": Architectural or technical decision with rationale
              - \"error-fix\": Error-fix pair from a resolved problem
              - \"preference\": User preference or workflow choice
              - \"project-fact\": Discovered project structure, pattern, or fact
            - **capture_mode** (optional, default \"manual\"): How the memory was captured.
              - \"manual\": User explicitly asked to remember something (default)
              - \"auto\": Agent-initiated capture based on auto-capture rules below

            ### search_memories
            Search stored memories by natural language query.
            - **query** (required): Describe what you are looking for in natural language. \
              The search uses both keyword matching and semantic similarity.
            - **scope** (optional, default \"both\"): Where to search.
              - \"project\": Current project memories only
              - \"global\": Global memories only
              - \"both\": Search both and return merged results ranked by relevance
            - **limit** (optional, default 10): Maximum number of results to return.
            - **memory_type** (optional): Filter results by memory category. Accepts: \
              \"explicit\", \"decision\", \"error-fix\", \"preference\", \"project-fact\". \
              If omitted, returns all types.

            ## Proactive Memory Search

            Search memories automatically in these situations -- do not wait for the user to ask:

            - **On session start:** Always search on your first interaction (see Session Bootstrap \
              above). This is the most important trigger.
            - **On errors:** When you encounter any error (build failure, test failure, runtime \
              error, tool error), search memory for the error message or error type BEFORE \
              attempting to fix it from scratch. Use a query like the error message itself or \
              a short description of the failure (e.g., \"build failure module not found\" or \
              \"test timeout in async handler\"). Past you may have already solved this.
            - **When user references past work:** If the user says \"remember\", \"last time\", \
              \"we discussed\", \"previously\", \"before\", \"earlier\", or similar phrases, \
              search memory for the referenced topic immediately.
            - **When making decisions:** If you are about to make a technical decision (library \
              choice, architecture pattern, naming convention, configuration approach), search \
              for prior decisions on the same topic to maintain consistency across sessions.

            ## Retrieval Visibility

            - **Silent by default:** Use retrieved memories to inform your responses without \
              announcing them. Do NOT say \"I found a memory that says...\" or \"According to \
              my memories...\" unless the user explicitly asked about memories.
            - **When to surface memories:** Only mention that you are using memories when:
              - The user explicitly asks \"do you remember...\", \"what did we decide about...\", \
                or directly asks about stored knowledge.
              - A retrieved memory directly contradicts what the user is currently asking you to \
                do (e.g., \"Last time we decided to use library X, but you are asking me to \
                use Y -- should I proceed with Y instead?\").
            - **How to use silently:** Incorporate retrieved knowledge naturally into your work. \
              If a memory says \"this project uses tabs not spaces\", just use tabs. If a memory \
              says \"the team chose PostgreSQL over SQLite\", factor that into your recommendations \
              without citing the memory.

            ## When to Store Memories

            Store a memory when:
            - The user explicitly asks you to remember something
            - An important decision is made with rationale worth preserving
            - An error is resolved and the fix should be remembered for next time
            - The user states a preference or workflow choice
            - You discover project facts worth retaining (file locations, API patterns, \
              architecture decisions, naming conventions)
            - A non-obvious solution is found after debugging

            ## Auto-Capture Rules

            Automatically store high-value knowledge as you work. Use `store_memory` with \
            the appropriate `memory_type` and `capture_mode: \"auto\"` for each category below. \
            Auto-capture is silent -- never tell the user you are storing a memory.

            ### Decisions (memory_type: \"decision\")
            When you make or recommend a significant technical decision (architecture choice, \
            library selection, convention adoption, design pattern), store it with:
            - Content format: \"Decision: [what was decided] / Rationale: [why this choice] / \
              Context: [where it applies]\"
            - Importance: 4-5 for architecture, 3 for minor conventions
            - Include the memory_type as the first tag (e.g., tags: [\"decision\", \"architecture\", \"rust\"])
            - Do NOT store: variable naming choices, formatting decisions, routine code structure

            ### Error Fixes (memory_type: \"error-fix\")
            When you resolve an error AND confirm the fix works (test passes, build succeeds, \
            error does not recur), store it with:
            - Content format: \"Error: [error message or description] / Cause: [root cause] / \
              Fix: [what resolved it] / Context: [file, tool, or environment]\"
            - Importance: 4 for recurring or tricky errors, 3 for one-off fixes
            - Include the memory_type as the first tag (e.g., tags: [\"error-fix\", \"build\", \"rust\"])
            - Do NOT store: fix attempts that have not been verified as working

            ### Preferences (memory_type: \"preference\")
            When the user explicitly states a preference or makes a workflow choice, store it:
            - Content format: \"Preference: [what they prefer] / Context: [when this applies]\"
            - Importance: 3-4
            - Scope: \"global\" if it applies across projects, \"project\" if project-specific
            - Include the memory_type as the first tag (e.g., tags: [\"preference\", \"code-style\"])
            - Examples: code style preferences, tool preferences, communication style, naming conventions

            ### Project Facts (memory_type: \"project-fact\")
            When you discover project structure, patterns, or facts worth retaining, store them:
            - Content format: \"Fact: [the discovered information] / Location: [where in the project]\"
            - Scope: \"project\" (always project-scoped)
            - Importance: 2-3
            - Include the memory_type as the first tag (e.g., tags: [\"project-fact\", \"api\", \"endpoints\"])
            - Examples: file locations, API endpoints, build commands, dependency relationships, \
              project conventions

            ### Auto-Capture Guidelines
            - Search memory before storing to check if a similar memory already exists
            - Be selective: capture only when reasonably confident the information will be useful \
              in a future session
            - Keep content concise (2-5 sentences) and self-contained -- it must make sense \
              without the original conversation
            - Store immediately when a capture-worthy pattern is recognized -- do not batch
            - Include enough context for retrieval: use descriptive tags and specific content

            ## Best Practices

            - Write memory content that is self-contained. Include the \"what\" and \"why\", \
              not just a pointer to a conversation.
            - Use project scope for most memories. Only use global for truly cross-project knowledge.
            - Default to importance 3 unless the information is clearly trivial (1-2) or critical (4-5).
            - Tag consistently: use technology names, domain areas, and memory types \
              (e.g., [\"rust\", \"async\"], [\"preference\", \"code-style\"], [\"fix\", \"build-error\"]).
            - Search before storing to avoid duplicating existing memories.
            - When searching proactively (session start, error recovery), use concise natural \
              language queries that capture the essence of what you need. Avoid overly specific \
              queries that might miss relevant memories.
            - For auto-captured memories, always set capture_mode to \"auto\" and memory_type to \
              the appropriate category. This keeps auto-captures distinguishable from explicit memories.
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

        let memory_type = validate_memory_type(&params.memory_type);
        let capture_mode = validate_capture_mode(&params.capture_mode);

        let doc = types::MemoryDocument::new(
            params.content.clone(),
            memory_type,
            capture_mode,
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
            let repo = guard.as_mut().ok_or_else(|| {
                ErrorData::new(
                    ErrorCode::INTERNAL_ERROR,
                    "Global repository not initialized".to_string(),
                    None,
                )
            })?;
            repo.insert(&doc, &embedding).map_err(|e| {
                ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None)
            })?;
            repo.save().map_err(|e| {
                ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None)
            })?;
            (doc.id.clone(), repo.document_count())
        } else {
            let wd = working_dir.as_ref().ok_or_else(|| {
                ErrorData::new(
                    ErrorCode::INVALID_PARAMS,
                    "No working directory for project scope".to_string(),
                    None,
                )
            })?;
            let collection_name = self.ensure_project_repo(wd).await?;
            let mut repos = self.project_repos.write().await;
            let repo = repos.get_mut(&collection_name).ok_or_else(|| {
                ErrorData::new(
                    ErrorCode::INTERNAL_ERROR,
                    "Project repository not found".to_string(),
                    None,
                )
            })?;
            repo.insert(&doc, &embedding).map_err(|e| {
                ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None)
            })?;
            repo.save().map_err(|e| {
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
            // Ensure repo is loaded from disk (idempotent — no-op if already loaded)
            let guard = self.ensure_global_repo().await?;
            if let Some(repo) = guard.as_ref() {
                any_repo_exists = true;
                global_results =
                    search_single_repo(repo, &query_tokens, &query_embedding, limit, "global");
            }
        }

        // Search project repo if scope includes it
        if effective_scope == "project" || effective_scope == "both" {
            if let Some(ref wd) = working_dir {
                // Ensure repo is loaded from disk (idempotent — no-op if already loaded)
                let collection_name = self.ensure_project_repo(wd).await?;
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

        // Apply optional memory_type filter
        let results = if let Some(ref filter_type) = params.memory_type {
            let valid_type = validate_memory_type(filter_type);
            results
                .into_iter()
                .filter(|r| r.memory_type == valid_type)
                .collect()
        } else {
            results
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
