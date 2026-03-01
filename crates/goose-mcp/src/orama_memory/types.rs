use rmcp::schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Core memory document stored in the index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryDocument {
    /// Unique identifier (UUID v4)
    pub id: String,
    /// Memory text content
    pub content: String,
    /// Type of memory: "explicit" for Phase 2
    pub memory_type: String,
    /// How the memory was captured: "manual" for Phase 2
    pub capture_mode: String,
    /// Optional context about where memory came from
    pub source: Option<String>,
    /// ISO 8601 timestamp
    pub timestamp: String,
    /// Free-form categorization tags
    pub tags: Vec<String>,
    /// "global" or working directory path
    pub project_context: String,
    /// Agent-assigned importance score (1-5)
    pub importance: u8,
}

impl MemoryDocument {
    /// Create a new memory document with auto-generated ID and timestamp.
    pub fn new(
        content: String,
        memory_type: String,
        capture_mode: String,
        source: Option<String>,
        tags: Vec<String>,
        project_context: String,
        importance: u8,
    ) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            content,
            memory_type,
            capture_mode,
            source,
            timestamp: chrono::Utc::now().to_rfc3339(),
            tags,
            project_context,
            importance: importance.clamp(1, 5),
        }
    }
}

/// Input parameters for the store_memory tool.
#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct StoreMemoryParams {
    /// The memory content to store
    pub content: String,
    /// Optional tags for categorization
    #[serde(default)]
    pub tags: Vec<String>,
    /// Importance score from 1 (low) to 5 (critical). Agent decides based on context.
    pub importance: u8,
    /// Storage scope: "project" for current project only, "global" for all projects
    #[serde(default = "default_scope")]
    pub scope: String,
    /// Optional source context (e.g., file being edited, conversation topic)
    pub source: Option<String>,
    /// Memory category: "explicit" (default), "decision", "error-fix", "preference", "project-fact"
    #[serde(default = "default_memory_type")]
    pub memory_type: String,
    /// Capture mode: "manual" (default, user-prompted) or "auto" (agent-initiated)
    #[serde(default = "default_capture_mode")]
    pub capture_mode: String,
}

fn default_scope() -> String {
    "project".to_string()
}

fn default_memory_type() -> String {
    "explicit".to_string()
}

fn default_capture_mode() -> String {
    "manual".to_string()
}

/// Input parameters for the search_memories tool.
#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct SearchMemoriesParams {
    /// The search query - natural language describing what you're looking for
    pub query: String,
    /// Search scope: "project" (current project only), "global" (global only), "both" (default - searches both and merges results)
    #[serde(default = "default_both_scope")]
    pub scope: String,
    /// Maximum number of results to return (default: 10)
    #[serde(default = "default_limit")]
    pub limit: usize,
    /// Optional filter by memory type: "explicit", "decision", "error-fix", "preference", "project-fact". If omitted, returns all types.
    #[serde(default)]
    pub memory_type: Option<String>,
}

fn default_both_scope() -> String {
    "both".to_string()
}

fn default_limit() -> usize {
    10
}

/// A single search result returned by search_memories.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    /// Memory document ID
    pub id: String,
    /// Memory content text
    pub content: String,
    /// Normalized relevance score (0.0 to 1.0), combining RRF score and importance weight
    pub relevance_score: f64,
    /// Agent-assigned importance (1-5)
    pub importance: u8,
    /// Tags associated with this memory
    pub tags: Vec<String>,
    /// ISO 8601 timestamp of when the memory was stored
    pub timestamp: String,
    /// Type of memory (e.g., "explicit")
    pub memory_type: String,
    /// Scope where this memory was stored: "global" or "project"
    pub scope: String,
}
