#pragma once

#include "ggml-cpp.h"
#include "llama-model.h"
#include "llama-hparams.h"
#include <vector>
#include <memory>
#include <unordered_map>

//
// RWKV Embedding Adapter - Scalable Implementation
// 
// Implements a scalable RWKV state-based embedding architecture:
// - Dynamic configuration for any RWKV model size
// - Head-specific Linear + LayerNorm projections
// - Variable output dimensions per head (adaptive scaling)
// - Memory-efficient processing for large models
// - Batch processing support
//

enum rwkv_embedding_mode {
    RWKV_EMBEDDING_MODE_FIXED,      // Fixed projection dimensions
    RWKV_EMBEDDING_MODE_ADAPTIVE,   // Adaptive based on model size
    RWKV_EMBEDDING_MODE_PROPORTIONAL // Proportional to model complexity
};

struct rwkv_embedding_config {
    // Model detection (auto-filled if left as 0)
    int n_layers = 0;              // Number of layers (auto-detected)
    int n_heads = 0;               // Number of heads per layer (auto-detected)
    int head_size = 0;             // RWKV head size (auto-detected)
    int n_embd = 0;                // Model embedding size (auto-detected)
    
    // Embedding configuration
    int embedding_dim = 768;       // Final embedding dimension
    rwkv_embedding_mode mode = RWKV_EMBEDDING_MODE_ADAPTIVE;
    
    // Projection dimension control
    int min_proj_dim = 8;          // Min projection dimension
    int max_proj_dim = 32;         // Max projection dimension
    float proj_dim_scale = 1.0f;   // Scale factor for projection dimensions
    
    // Memory and performance
    size_t max_memory_mb = 2048;   // Maximum memory usage in MB
    int batch_size = 1;            // Batch processing size
    bool use_quantization = false; // Use quantized projections
    float layer_norm_eps = 1e-5f;  // LayerNorm epsilon
    
    // Advanced options
    bool enable_layer_grouping = false;  // Group similar layers
    int layer_group_size = 4;            // Size of each layer group
    bool use_residual_connections = false; // Add residual connections
};

struct rwkv_model_info {
    std::string architecture;
    int n_layers;
    int n_heads;
    int head_size;
    int n_embd;
    size_t state_size;
    size_t parameter_count;
    bool is_recurrent;
};

struct rwkv_embedding_batch {
    std::vector<ggml_tensor*> states;
    std::vector<std::vector<float>> embeddings;
    std::vector<bool> success;
    std::vector<std::string> errors;
};

class rwkv_embedding_adapter_scalable {
public:
    explicit rwkv_embedding_adapter_scalable(const rwkv_embedding_config& config = rwkv_embedding_config{});
    ~rwkv_embedding_adapter_scalable();

    // Auto-configuration from model
    bool configure_from_model(const llama_model& model);
    bool configure_from_info(const rwkv_model_info& info);
    
    // Manual configuration
    bool configure(const rwkv_embedding_config& config);
    
    // Initialize the adapter parameters
    bool initialize(ggml_backend_t backend);
    
    // Extract embedding from RWKV state
    ggml_tensor* extract_embedding(ggml_context* ctx, ggml_tensor* state);
    
    // Batch processing
    rwkv_embedding_batch extract_embeddings_batch(ggml_context* ctx, const std::vector<ggml_tensor*>& states);
    
    // Memory-efficient processing for large models
    ggml_tensor* extract_embedding_streaming(ggml_context* ctx, ggml_tensor* state, int chunk_size = 0);
    
    // Getters
    size_t get_param_count() const { return param_count_; }
    size_t get_memory_usage() const { return memory_usage_; }
    rwkv_model_info get_model_info() const { return model_info_; }
    rwkv_embedding_config get_config() const { return config_; }
    
    // Save/load parameters
    bool save_weights(const std::string& path);
    bool load_weights(const std::string& path);
    
    // Validation
    bool validate_configuration() const;
    bool is_compatible_with_model(const llama_model& model) const;

private:
    rwkv_embedding_config config_;
    rwkv_model_info model_info_;
    ggml_backend_t backend_ = nullptr;
    
    // Parameter storage (organized for memory efficiency)
    std::vector<ggml_tensor*> head_projections_;    // Head-specific projections
    std::vector<ggml_tensor*> head_ln_weights_;     // LayerNorm weights
    std::vector<ggml_tensor*> head_ln_biases_;      // LayerNorm biases
    
    // Grouped parameters (if layer grouping enabled)
    std::unordered_map<int, ggml_tensor*> group_projections_;
    std::unordered_map<int, ggml_tensor*> group_ln_weights_;
    std::unordered_map<int, ggml_tensor*> group_ln_biases_;
    
    // Final projection layers
    ggml_tensor* final_projection_;
    ggml_tensor* final_ln_weight_;
    ggml_tensor* final_ln_bias_;
    
    // Residual connections (if enabled)
    ggml_tensor* residual_projection_;
    
    // Computed dimensions
    int total_heads_ = 0;
    int total_proj_dim_ = 0;
    size_t param_count_ = 0;
    size_t memory_usage_ = 0;
    
    // Helper functions
    bool detect_model_configuration(const llama_model& model);
    void calculate_adaptive_dimensions();
    void calculate_memory_requirements();
    bool validate_memory_constraints();
    
    // Parameter management
    void create_parameters(ggml_context* ctx);
    void create_grouped_parameters(ggml_context* ctx);
    void optimize_parameter_layout();
    
    // Projection functions
    int get_head_projection_dim(int layer_idx, int head_idx) const;
    int get_group_projection_dim(int group_idx) const;
    ggml_tensor* apply_head_projection(ggml_context* ctx, ggml_tensor* head_state, int head_idx);
    ggml_tensor* apply_group_projection(ggml_context* ctx, ggml_tensor* group_state, int group_idx);
    ggml_tensor* apply_layer_norm(ggml_context* ctx, ggml_tensor* input, 
                                  ggml_tensor* weight, ggml_tensor* bias);
    
    // Memory management
    ggml_tensor* extract_embedding_chunked(ggml_context* ctx, ggml_tensor* state, 
                                          int start_head, int end_head);
    std::vector<int> calculate_optimal_chunks(int total_heads, size_t memory_limit) const;
    
    // Utility functions
    float calculate_model_complexity() const;
    int estimate_optimal_embedding_dim() const;
    bool should_use_quantization() const;
};

// Factory functions
std::unique_ptr<rwkv_embedding_adapter_scalable> create_scalable_rwkv_embedding_adapter(
    const llama_model& model, 
    const rwkv_embedding_config& config = rwkv_embedding_config{});

std::unique_ptr<rwkv_embedding_adapter_scalable> create_auto_configured_adapter(
    const llama_model& model,
    int target_embedding_dim = 768,
    size_t max_memory_mb = 2048);

// Utility functions
rwkv_model_info extract_rwkv_model_info(const llama_model& model);
rwkv_embedding_config create_adaptive_config(const rwkv_model_info& info, 
                                            int target_embedding_dim = 768);
bool validate_rwkv_compatibility(const llama_model& model);