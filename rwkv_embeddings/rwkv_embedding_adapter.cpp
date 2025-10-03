#include "rwkv_embedding_adapter.h"
#include "llama-impl.h"
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

rwkv_embedding_adapter::rwkv_embedding_adapter(const rwkv_embedding_config& config)
    : config_(config) {
    
    // Calculate dimensions (will be updated if auto-detecting from model)
    total_heads_ = config_.n_layers * config_.n_heads;
    
    std::cout << "RWKV Embedding Adapter initialized with scalable configuration" << std::endl;
    std::cout << "  Layers: " << config_.n_layers << ", Heads: " << config_.n_heads 
              << ", Head size: " << config_.head_size << std::endl;
    std::cout << "  Auto-scaling: " << (config_.auto_scale ? "enabled" : "disabled") << std::endl;
    std::cout << "  Memory-efficient: " << (config_.use_memory_efficient ? "enabled" : "disabled") << std::endl;
}

rwkv_embedding_adapter::~rwkv_embedding_adapter() {
    if (backend_) {
        ggml_backend_free(backend_);
    }
}

void rwkv_embedding_adapter::auto_configure_from_model(const llama_model& model) {
    // Auto-detect model configuration
    if (config_.n_layers == 0) {
        config_.n_layers = model.hparams.n_layer;
    }
    if (config_.n_heads == 0) {
        config_.n_heads = model.hparams.n_head;
    }
    if (config_.head_size == 0) {
        config_.head_size = model.hparams.wkv_head_size;
    }
    if (config_.n_embd == 0) {
        config_.n_embd = model.hparams.n_embd;
    }
    
    // Update total heads
    total_heads_ = config_.n_layers * config_.n_heads;
    
    std::cout << "Auto-detected configuration:" << std::endl;
    std::cout << "  Architecture: " << llm_arch_name(model.arch) << std::endl;
    std::cout << "  Layers: " << config_.n_layers << std::endl;
    std::cout << "  Heads per layer: " << config_.n_heads << std::endl;
    std::cout << "  Head size: " << config_.head_size << std::endl;
    std::cout << "  Model embedding: " << config_.n_embd << std::endl;
}

void rwkv_embedding_adapter::calculate_scalable_dimensions() {
    if (config_.auto_scale) {
        // Scale projection dimensions based on model size
        float model_size_factor = std::log1f(total_heads_) / std::log1f(384.0f); // Normalize to G1a 0.4B
        
        // Adjust projection dimensions based on model size
        config_.min_proj_dim = std::max(4, (int)(8 * model_size_factor));
        config_.max_proj_dim = std::max(16, (int)(32 * model_size_factor));
        
        // Scale embedding dimension based on model size
        if (config_.embedding_dim == 768) {  // Default value
            config_.embedding_dim = std::min(1024, std::max(512, (int)(768 * model_size_factor)));
        }
        
        std::cout << "Auto-scaled dimensions:" << std::endl;
        std::cout << "  Projection range: [" << config_.min_proj_dim << ", " << config_.max_proj_dim << "]" << std::endl;
        std::cout << "  Embedding dim: " << config_.embedding_dim << std::endl;
    }
    
    // Calculate projection dimensions for each head
    head_projection_dims_.clear();
    head_projection_dims_.reserve(total_heads_);
    
    for (int l = 0; l < config_.n_layers; ++l) {
        for (int h = 0; h < config_.n_heads; ++h) {
            head_projection_dims_.push_back(get_head_projection_dim(l, h));
        }
    }
    
    // Calculate total projection dimension
    total_proj_dim_ = 0;
    for (int dim : head_projection_dims_) {
        total_proj_dim_ += dim;
    }
    
    // Calculate parameter count
    param_count_ = 0;
    // Head projections: total_heads * (head_size^2 * proj_dim)
    for (int dim : head_projection_dims_) {
        param_count_ += config_.head_size * config_.head_size * dim;
    }
    // Head LayerNorm: total_heads * (proj_dim * 2)
    for (int dim : head_projection_dims_) {
        param_count_ += dim * 2;
    }
    // Final projection: total_proj_dim * embedding_dim
    param_count_ += total_proj_dim_ * config_.embedding_dim;
    // Final LayerNorm: embedding_dim * 2
    param_count_ += config_.embedding_dim * 2;
    
    // Calculate memory usage (4 bytes per float)
    memory_usage_ = param_count_ * 4;
    
    // Check if we exceed parameter limits
    if (param_count_ > config_.max_total_params) {
        std::cout << "Warning: Parameter count (" << param_count_ 
                  << ") exceeds maximum (" << config_.max_total_params << ")" << std::endl;
        
        // Scale down to fit within limits
        float scale_factor = (float)config_.max_total_params / param_count_;
        config_.min_proj_dim = std::max(4, (int)(config_.min_proj_dim * scale_factor));
        config_.max_proj_dim = std::max(8, (int)(config_.max_proj_dim * scale_factor));
        
        // Recalculate
        calculate_scalable_dimensions();
        return;
    }
    
    std::cout << "Final configuration:" << std::endl;
    std::cout << "  Total heads: " << total_heads_ << std::endl;
    std::cout << "  Total projection dim: " << total_proj_dim_ << std::endl;
    std::cout << "  Parameter count: " << param_count_ << " (" << (param_count_ / 1e6f) << "M)" << std::endl;
    std::cout << "  Memory usage: " << (memory_usage_ / 1024 / 1024) << " MB" << std::endl;
    std::cout << "  Large model: " << (is_large_model() ? "Yes" : "No") << std::endl;
}

void rwkv_embedding_adapter::create_parameter_batches() {
    if (!config_.use_memory_efficient || total_heads_ <= config_.batch_size) {
        // No batching needed for small models
        layer_batches_.resize(1);
        for (int i = 0; i < total_heads_; ++i) {
            layer_batches_[0].push_back(i);
        }
        return;
    }
    
    // Create batches for memory-efficient processing
    layer_batches_.clear();
    std::vector<int> current_batch;
    
    for (int i = 0; i < total_heads_; ++i) {
        current_batch.push_back(i);
        
        if (current_batch.size() >= config_.batch_size) {
            layer_batches_.push_back(current_batch);
            current_batch.clear();
        }
    }
    
    // Add remaining heads
    if (!current_batch.empty()) {
        layer_batches_.push_back(current_batch);
    }
    
    std::cout << "Created " << layer_batches_.size() << " batches for memory-efficient processing" << std::endl;
}

bool rwkv_embedding_adapter::initialize(ggml_backend_t backend) {
    backend_ = backend;
    
    // Calculate scalable dimensions if not already done
    if (head_projection_dims_.empty()) {
        calculate_scalable_dimensions();
        create_parameter_batches();
    }
    
    // Create parameter context
    size_t param_size = param_count_ * sizeof(float) + total_heads_ * 3 * ggml_tensor_overhead() + 3 * ggml_tensor_overhead();
    ggml_init_params params = {
        /*.mem_size   =*/ param_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    
    ggml_context* param_ctx = ggml_init(params);
    if (!param_ctx) {
        std::cerr << "Failed to create parameter context" << std::endl;
        return false;
    }
    
    create_parameters(param_ctx);
    
    // Allocate parameters on backend
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(param_ctx, backend_);
    if (!buf) {
        std::cerr << "Failed to allocate parameter tensors" << std::endl;
        ggml_free(param_ctx);
        return false;
    }
    
    // Initialize parameters with small random values
    std::vector<float> random_data;
    random_data.reserve(param_count_);
    
    // Simple initialization - in practice, you'd want proper initialization
    for (size_t i = 0; i < param_count_; ++i) {
        random_data.push_back((float)rand() / RAND_MAX * 0.02f - 0.01f);
    }
    
    // Copy random data to tensors (simplified - in practice you'd do this per tensor)
    size_t offset = 0;
    for (auto* tensor : head_projections_) {
        size_t tensor_size = ggml_nelements(tensor);
        if (offset + tensor_size <= random_data.size()) {
            ggml_set_tensor(tensor, random_data.data() + offset);
            offset += tensor_size;
        }
    }
    
    ggml_free(param_ctx);
    return true;
}

int rwkv_embedding_adapter::get_head_projection_dim(int layer_idx, int head_idx) const {
    // Linear interpolation from min_proj_dim to max_proj_dim
    float ratio = (float)layer_idx / (config_.n_layers - 1);
    int dim = config_.min_proj_dim + (int)(ratio * (config_.max_proj_dim - config_.min_proj_dim));
    return dim;
}

void rwkv_embedding_adapter::create_parameters(ggml_context* ctx) {
    head_projections_.clear();
    head_ln_weights_.clear();
    head_ln_biases_.clear();
    
    // Create head-specific parameters
    for (int l = 0; l < config_.n_layers; ++l) {
        for (int h = 0; h < config_.n_heads; ++h) {
            int head_idx = l * config_.n_heads + h;
            int proj_dim = get_head_projection_dim(l, h);
            
            // Projection matrix: (head_size^2, proj_dim)
            ggml_tensor* proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 
                                                  config_.head_size * config_.head_size, 
                                                  proj_dim);
            ggml_format_name(proj, "head_proj_l%d_h%d", l, h);
            head_projections_.push_back(proj);
            
            // LayerNorm weight: proj_dim
            ggml_tensor* ln_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, proj_dim);
            ggml_format_name(ln_w, "head_ln_w_l%d_h%d", l, h);
            head_ln_weights_.push_back(ln_w);
            
            // LayerNorm bias: proj_dim
            ggml_tensor* ln_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, proj_dim);
            ggml_format_name(ln_b, "head_ln_b_l%d_h%d", l, h);
            head_ln_biases_.push_back(ln_b);
        }
    }
    
    // Final projection: (total_proj_dim, embedding_dim)
    final_projection_ = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, total_proj_dim_, config_.embedding_dim);
    ggml_format_name(final_projection_, "final_proj");
    
    // Final LayerNorm
    final_ln_weight_ = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config_.embedding_dim);
    ggml_format_name(final_ln_weight_, "final_ln_w");
    
    final_ln_bias_ = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config_.embedding_dim);
    ggml_format_name(final_ln_bias_, "final_ln_b");
}

ggml_tensor* rwkv_embedding_adapter::apply_layer_norm(ggml_context* ctx, ggml_tensor* input, 
                                                      ggml_tensor* weight, ggml_tensor* bias) {
    // LayerNorm: normalize along last dimension
    ggml_tensor* mean = ggml_mean(ctx, input);
    ggml_tensor* mean_sq = ggml_mean(ctx, ggml_mul(ctx, input, input));
    ggml_tensor* var = ggml_sub(ctx, mean_sq, ggml_mul(ctx, mean, mean));
    ggml_tensor* var_eps = ggml_add(ctx, var, ggml_new_f32(ctx, config_.layer_norm_eps));
    ggml_tensor* std_dev = ggml_sqrt(ctx, var_eps);
    ggml_tensor* normalized = ggml_div(ctx, ggml_sub(ctx, input, mean), std_dev);
    ggml_tensor* scaled = ggml_mul(ctx, normalized, weight);
    ggml_tensor* result = ggml_add(ctx, scaled, bias);
    
    return result;
}

ggml_tensor* rwkv_embedding_adapter::apply_head_projection(ggml_context* ctx, ggml_tensor* head_state, int head_idx) {
    // head_state: (head_size * head_size)
    // Apply linear projection: (head_size^2, proj_dim)
    ggml_tensor* proj = ggml_mul_mat(ctx, head_projections_[head_idx], head_state);
    
    // Apply LayerNorm
    ggml_tensor* normalized = apply_layer_norm(ctx, proj, 
                                               head_ln_weights_[head_idx], 
                                               head_ln_biases_[head_idx]);
    
    return normalized;
}

ggml_tensor* rwkv_embedding_adapter::process_head_batch(ggml_context* ctx, ggml_tensor* state, 
                                                        const std::vector<int>& head_indices) {
    std::vector<ggml_tensor*> head_outputs;
    head_outputs.reserve(head_indices.size());
    
    for (int head_idx : head_indices) {
        // Extract head state: (head_size * head_size)
        ggml_tensor* head_state = ggml_view_1d(ctx, state, 
                                               config_.head_size * config_.head_size,
                                               head_idx * config_.head_size * config_.head_size * sizeof(float));
        
        // Apply head-specific projection
        ggml_tensor* head_output = apply_head_projection(ctx, head_state, head_idx);
        head_outputs.push_back(head_output);
    }
    
    // Concatenate batch outputs
    ggml_tensor* batch_output = ggml_concat(ctx, head_outputs.data(), head_outputs.size());
    return batch_output;
}

std::vector<ggml_tensor*> rwkv_embedding_adapter::extract_embeddings_batch(ggml_context* ctx, 
                                                                          const std::vector<ggml_tensor*>& states) {
    std::vector<ggml_tensor*> embeddings;
    embeddings.reserve(states.size());
    
    for (ggml_tensor* state : states) {
        ggml_tensor* embedding = extract_embedding(ctx, state);
        embeddings.push_back(embedding);
    }
    
    return embeddings;
}

ggml_tensor* rwkv_embedding_adapter::extract_embedding_streaming(ggml_context* ctx, ggml_tensor* state, 
                                                               int start_layer, int end_layer) {
    if (end_layer == -1) {
        end_layer = config_.n_layers;
    }
    
    std::vector<ggml_tensor*> layer_outputs;
    
    // Process layers in range [start_layer, end_layer)
    for (int l = start_layer; l < end_layer && l < config_.n_layers; ++l) {
        std::vector<ggml_tensor*> head_outputs;
        
        for (int h = 0; h < config_.n_heads; ++h) {
            int head_idx = l * config_.n_heads + h;
            
            // Extract head state
            ggml_tensor* head_state = ggml_view_1d(ctx, state, 
                                                   config_.head_size * config_.head_size,
                                                   head_idx * config_.head_size * config_.head_size * sizeof(float));
            
            // Apply projection
            ggml_tensor* head_output = apply_head_projection(ctx, head_state, head_idx);
            head_outputs.push_back(head_output);
        }
        
        // Concatenate heads in this layer
        ggml_tensor* layer_output = ggml_concat(ctx, head_outputs.data(), head_outputs.size());
        layer_outputs.push_back(layer_output);
    }
    
    // Concatenate all processed layers
    ggml_tensor* concatenated = ggml_concat(ctx, layer_outputs.data(), layer_outputs.size());
    
    // Apply final projection (may need adjustment for partial layers)
    ggml_tensor* final_proj = ggml_mul_mat(ctx, final_projection_, concatenated);
    ggml_tensor* embedding = apply_layer_norm(ctx, final_proj, final_ln_weight_, final_ln_bias_);
    
    return embedding;
}

std::string rwkv_embedding_adapter::get_model_info() const {
    std::ostringstream oss;
    oss << "RWKV Embedding Adapter Information:" << std::endl;
    oss << "  Model configuration:" << std::endl;
    oss << "    Layers: " << config_.n_layers << std::endl;
    oss << "    Heads per layer: " << config_.n_heads << std::endl;
    oss << "    Head size: " << config_.head_size << std::endl;
    oss << "    Model embedding: " << config_.n_embd << std::endl;
    oss << "  Adapter configuration:" << std::endl;
    oss << "    Embedding dimension: " << config_.embedding_dim << std::endl;
    oss << "    Projection range: [" << config_.min_proj_dim << ", " << config_.max_proj_dim << "]" << std::endl;
    oss << "    Total heads: " << total_heads_ << std::endl;
    oss << "    Total projection dim: " << total_proj_dim_ << std::endl;
    oss << "    Parameter count: " << param_count_ << " (" << (param_count_ / 1e6f) << "M)" << std::endl;
    oss << "    Memory usage: " << (memory_usage_ / 1024 / 1024) << " MB" << std::endl;
    oss << "    Large model: " << (is_large_model() ? "Yes" : "No") << std::endl;
    oss << "    Auto-scaling: " << (config_.auto_scale ? "Enabled" : "Disabled") << std::endl;
    oss << "    Memory-efficient: " << (config_.use_memory_efficient ? "Enabled" : "Disabled") << std::endl;
    if (config_.use_memory_efficient) {
        oss << "    Batch count: " << layer_batches_.size() << std::endl;
    }
    
    return oss.str();
}

ggml_tensor* rwkv_embedding_adapter::extract_embedding(ggml_context* ctx, ggml_tensor* state) {
    // state: (n_layers * n_heads, head_size * head_size)
    
    if (config_.use_memory_efficient && layer_batches_.size() > 1) {
        // Process in batches for memory efficiency
        std::vector<ggml_tensor*> batch_outputs;
        
        for (const auto& batch : layer_batches_) {
            ggml_tensor* batch_output = process_head_batch(ctx, state, batch);
            batch_outputs.push_back(batch_output);
        }
        
        // Concatenate all batch outputs
        ggml_tensor* concatenated = ggml_concat(ctx, batch_outputs.data(), batch_outputs.size());
        
        // Final projection
        ggml_tensor* final_proj = ggml_mul_mat(ctx, final_projection_, concatenated);
        ggml_tensor* embedding = apply_layer_norm(ctx, final_proj, final_ln_weight_, final_ln_bias_);
        
        return embedding;
    } else {
        // Process all heads at once (for smaller models)
        std::vector<ggml_tensor*> head_outputs;
        
        for (int l = 0; l < config_.n_layers; ++l) {
            for (int h = 0; h < config_.n_heads; ++h) {
                int head_idx = l * config_.n_heads + h;
                
                // Extract head state: (head_size * head_size)
                ggml_tensor* head_state = ggml_view_1d(ctx, state, 
                                                       config_.head_size * config_.head_size,
                                                       head_idx * config_.head_size * config_.head_size * sizeof(float));
                
                // Apply head-specific projection
                ggml_tensor* head_output = apply_head_projection(ctx, head_state, head_idx);
                head_outputs.push_back(head_output);
            }
        }
        
        // Concatenate all head outputs
        ggml_tensor* concatenated = ggml_concat(ctx, head_outputs.data(), head_outputs.size());
        
        // Final projection: (total_proj_dim, embedding_dim)
        ggml_tensor* final_proj = ggml_mul_mat(ctx, final_projection_, concatenated);
        
        // Final LayerNorm
        ggml_tensor* embedding = apply_layer_norm(ctx, final_proj, final_ln_weight_, final_ln_bias_);
        
        return embedding;
    }
}

bool rwkv_embedding_adapter::save_weights(const std::string& path) {
    // TODO: Implement weight saving
    std::cout << "Save weights not yet implemented" << std::endl;
    return false;
}

bool rwkv_embedding_adapter::load_weights(const std::string& path) {
    // TODO: Implement weight loading
    std::cout << "Load weights not yet implemented" << std::endl;
    return false;
}

std::unique_ptr<rwkv_embedding_adapter> create_rwkv_embedding_adapter(
    const llama_model& model, 
    const rwkv_embedding_config& config) {
    
    // Check if model is RWKV
    if (!llm_arch_is_recurrent(model.arch)) {
        std::cerr << "Model is not recurrent (RWKV/Mamba): " << llm_arch_name(model.arch) << std::endl;
        return nullptr;
    }
    
    // Create adapter with auto-detection
    auto adapter = std::make_unique<rwkv_embedding_adapter>(config);
    
    // Auto-configure from model
    adapter->auto_configure_from_model(model);
    
    // Calculate scalable dimensions
    adapter->calculate_scalable_dimensions();
    adapter->create_parameter_batches();
    
    return adapter;
}

std::unique_ptr<rwkv_embedding_adapter> create_rwkv_embedding_adapter_manual(
    const rwkv_embedding_config& config) {
    
    // Validate manual configuration
    if (config.n_layers <= 0 || config.n_heads <= 0 || config.head_size <= 0) {
        std::cerr << "Invalid manual configuration: must specify n_layers, n_heads, and head_size" << std::endl;
        return nullptr;
    }
    
    auto adapter = std::make_unique<rwkv_embedding_adapter>(config);
    
    // Calculate scalable dimensions
    adapter->calculate_scalable_dimensions();
    adapter->create_parameter_batches();
    
    return adapter;
}

rwkv_embedding_config detect_optimal_config(const llama_model& model, 
                                           int target_embedding_dim,
                                           size_t max_params) {
    
    rwkv_embedding_config config;
    
    // Auto-detect model parameters
    config.n_layers = model.hparams.n_layer;
    config.n_heads = model.hparams.n_head;
    config.head_size = model.hparams.wkv_head_size;
    config.n_embd = model.hparams.n_embd;
    config.embedding_dim = target_embedding_dim;
    config.max_total_params = max_params;
    
    // Calculate model size factor
    int total_heads = config.n_layers * config.n_heads;
    float model_size_factor = std::log1f(total_heads) / std::log1f(384.0f); // Normalize to G1a 0.4B
    
    // Set optimal projection dimensions
    config.min_proj_dim = std::max(4, (int)(8 * model_size_factor));
    config.max_proj_dim = std::max(16, (int)(32 * model_size_factor));
    
    // Enable auto-scaling and memory efficiency for large models
    config.auto_scale = true;
    config.use_memory_efficient = (total_heads > 100);
    
    // Adjust batch size based on model size
    if (total_heads > 2000) {
        config.batch_size = 16;
    } else if (total_heads > 1000) {
        config.batch_size = 32;
    } else {
        config.batch_size = 64;
    }
    
    std::cout << "Detected optimal configuration for " << llm_arch_name(model.arch) << ":" << std::endl;
    std::cout << "  Total heads: " << total_heads << std::endl;
    std::cout << "  Projection range: [" << config.min_proj_dim << ", " << config.max_proj_dim << "]" << std::endl;
    std::cout << "  Memory-efficient: " << (config.use_memory_efficient ? "Yes" : "No") << std::endl;
    std::cout << "  Batch size: " << config.batch_size << std::endl;
    
    return config;
}