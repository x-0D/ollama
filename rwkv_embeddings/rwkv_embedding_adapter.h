#pragma once

#include "ggml-cpp.h"
#include "llama-model.h"
#include "llama-hparams.h"
#include <vector>
#include <memory>

//
// RWKV Embedding Adapter
// 
// Implements the proposed RWKV state-based embedding architecture:
// - Head-specific Linear + LayerNorm projections
// - Variable output dimensions per head (8d for early, 32d for late, avg 16d)
// - Final projection to configurable embedding dimension
// - Fully scalable for RWKV models of any size (RWKV6, RWKV7, etc.)
//

struct rwkv_embedding_config {
    // Model configuration (auto-detected if left as 0)
    int n_layers = 0;            // Number of layers (auto-detected)
    int n_heads = 0;             // Number of heads per layer (auto-detected)
    int head_size = 0;           // RWKV head size (auto-detected)
    int n_embd = 0;              // Model embedding dimension (auto-detected)
    
    // Embedding configuration
    int embedding_dim = 768;     // Final embedding dimension
    int min_proj_dim = 8;        // Min projection dimension (early layers)
    int max_proj_dim = 32;       // Max projection dimension (late layers)
    float layer_norm_eps = 1e-5f; // LayerNorm epsilon
    
    // Scalability options
    bool auto_scale = true;      // Automatically scale dimensions based on model size
    float proj_dim_ratio = 0.25f; // Projection dimension ratio relative to head_size
    int max_total_params = 100000000; // Maximum total parameters (100M default)
    bool use_memory_efficient = true; // Use memory-efficient processing for large models
    int batch_size = 32;         // Batch size for processing heads
};

class rwkv_embedding_adapter {
public:
    explicit rwkv_embedding_adapter(const rwkv_embedding_config& config);
    ~rwkv_embedding_adapter();

    // Initialize the adapter parameters
    bool initialize(ggml_backend_t backend);
    
    // Extract embedding from RWKV state
    // state: RWKV state tensor of shape (n_layers * n_heads, head_size * head_size)
    ggml_tensor* extract_embedding(ggml_context* ctx, ggml_tensor* state);
    
    // Batch extraction for multiple states
    std::vector<ggml_tensor*> extract_embeddings_batch(ggml_context* ctx, 
                                                       const std::vector<ggml_tensor*>& states);
    
    // Streaming extraction for very large models
    ggml_tensor* extract_embedding_streaming(ggml_context* ctx, ggml_tensor* state, 
                                            int start_layer = 0, int end_layer = -1);
    
    // Get parameter count and memory usage
    size_t get_param_count() const { return param_count_; }
    size_t get_memory_usage() const { return memory_usage_; }
    
    // Get model information
    std::string get_model_info() const;
    
    // Scalability information
    bool is_large_model() const { return total_heads_ > 1000; }
    int get_total_heads() const { return total_heads_; }
    
    // Save/load parameters
    bool save_weights(const std::string& path);
    bool load_weights(const std::string& path);

private:
    rwkv_embedding_config config_;
    ggml_backend_t backend_ = nullptr;
    
    // Head-specific projection matrices and LayerNorm parameters
    std::vector<ggml_tensor*> head_projections_;    // (n_layers * n_heads) x (head_size^2, proj_dim)
    std::vector<ggml_tensor*> head_ln_weights_;     // (n_layers * n_heads) x proj_dim
    std::vector<ggml_tensor*> head_ln_biases_;      // (n_layers * n_heads) x proj_dim
    
    // Final projection layers
    ggml_tensor* final_projection_;     // (total_proj_dim, embedding_dim)
    ggml_tensor* final_ln_weight_;      // embedding_dim
    ggml_tensor* final_ln_bias_;        // embedding_dim
    
    // Computed dimensions
    int total_heads_ = 0;
    int total_proj_dim_ = 0;
    size_t param_count_ = 0;
    size_t memory_usage_ = 0;
    
    // Scalability helpers
    std::vector<int> head_projection_dims_;  // Pre-computed projection dimensions
    std::vector<std::vector<int>> layer_batches_;  // Batches for memory-efficient processing
    
    // Helper functions
    void auto_configure_from_model(const llama_model& model);
    void calculate_scalable_dimensions();
    int get_head_projection_dim(int layer_idx, int head_idx) const;
    void create_parameter_batches();
    void create_parameters(ggml_context* ctx);
    ggml_tensor* apply_head_projection(ggml_context* ctx, ggml_tensor* head_state, int head_idx);
    ggml_tensor* apply_layer_norm(ggml_context* ctx, ggml_tensor* input, 
                                  ggml_tensor* weight, ggml_tensor* bias);
    ggml_tensor* process_head_batch(ggml_context* ctx, ggml_tensor* state, 
                                   const std::vector<int>& head_indices);
};

// Factory function to create adapter from llama model (auto-detects configuration)
std::unique_ptr<rwkv_embedding_adapter> create_rwkv_embedding_adapter(
    const llama_model& model, 
    const rwkv_embedding_config& config = rwkv_embedding_config{});

// Factory function for custom configuration (fully manual)
std::unique_ptr<rwkv_embedding_adapter> create_rwkv_embedding_adapter_manual(
    const rwkv_embedding_config& config);

// Utility function to detect optimal configuration for a model
rwkv_embedding_config detect_optimal_config(const llama_model& model, 
                                           int target_embedding_dim = 768,
                                           size_t max_params = 100000000);