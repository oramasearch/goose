pub mod repository;
pub mod types;

use etcetera::{choose_app_strategy, AppStrategy};
use rmcp::{
    handler::server::router::tool::ToolRouter,
    model::{
        CallToolResult, Content, ErrorCode, ErrorData, Implementation, ServerCapabilities,
        ServerInfo,
    },
    tool, tool_handler, tool_router, ServerHandler,
};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::RwLock;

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
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
        "Memory storage and retrieval powered by semantic search. \
         Tools: store_memory, search_memories."
            .to_string()
    }
}

// Tool methods -- placeholder for now. Real tools added in Plans 02 and 03.
#[tool_router(router = tool_router)]
impl OramaMemoryServer {
    #[tool(name = "__placeholder", description = "placeholder - will be replaced")]
    async fn placeholder(&self) -> Result<CallToolResult, ErrorData> {
        Ok(CallToolResult::success(vec![Content::text("placeholder")]))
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
