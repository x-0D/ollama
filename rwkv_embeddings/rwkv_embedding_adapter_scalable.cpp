#include "rwkv_embedding_adapter_scalable.h"
#include "llama-impl.h"
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <sstream>

rwkv_embedding_adapter_scalable::rwkv_embedding_adapter_scalable(const rwkv_embedding_config& config)
    : config_(config) {
}

rwkv_embedding_adapter_scalable::~rwkv_embedding_adapter_scalable() {
    if (backend_) {
        ggml_backend_free(backend_);
    }
}

bool rwkv_embedding_adapter_scalable::configure_from_model(const llama_model& model) {
    std::cout << "Auto-configuring RWKV embedding adapter from model..." << std::endl;
    
    if (!detect_model_configuration(model)) {
        std::cerr << "Failed to detect model configuration" << std::endl;
        return false;
    }
    
    // Calculate adaptive dimensions based on model
    calculate_adaptive_dimensions();
    
    // Validate configuration
    if (!validate_configuration()) {
        std::cerr << "Invalid configuration detected" << std::endl;
        return false;
    }
    
    std::cout << "Configuration successful:" << std::endl;
    std::cout << "  Architecture: " << model_info_.architecture << std::endl;
    std::cout << "  Layers: " << model_info_.n_layers << std::endl;
    std::cout << "  Heads: " << model_info_.n_heads << std::endl;
    std::cout << "  Head size: " << model_info_.head_size << std::endl;
    std::cout << "  Total heads: " << total_heads_ << std::endl;
    std::cout << "  Projection dim: " << total_proj_dim_ << std::endl;
    std::cout << "  Parameters: " << param_count_ << std::endl;
    std::cout << "  Memory usage: " << memory_usage_ / (1024*1024) << " MB" << std::endl;
    
    return true;
}

bool rwkv_embedding_adapter_scalable::detect_model_configuration(const llama_model& model) {
    // Extract model information
    model_info_.architecture = llm_arch_name(model.arch);
    model_info_.n_layers = model.hparams.n_layer;
    model_info_.n_heads = model.hparams.n_head;
    model_info_.head_size = model.hparams.wkv_head_size;
    model_info_.n_embd = model.hparams.n_embd;
    model_info_.is_recurrent = llm_arch_is_recurrent(model.arch);
    
    // Validate that this is a RWKV model
    if (!model_info_.is_recurrent || model_info_.head_size == 0) {
        std::cerr << "Model is not a supported RWKV architecture" << std::endl;
        return false;
    }
    
    // Calculate state size
    model_info_.state_size = model_info_.n_layers * model_info_.n_heads * 
                             model_info_.head_size * model_info_.head_size;
    
    // Estimate parameter count (rough approximation)
    model_info_.parameter_count = 0; // Could be extracted from model if needed
    
    // Update config with detected values
    config_.n_layers = model_info_.n_layers;
    config_.n_heads = model_info_.n_heads;
    config_.head_size = model_info_.head_size;
    config_.n_embd = model_info_.n_embd;
    
    total_heads_ = config_.n_layers * config_.n_heads;
    
    return true;
}

void rwkv_embedding_adapter_scalable::calculate_adaptive_dimensions() {
    std::cout << "Calculating adaptive dimensions for model..." << std::endl;
    
    float model_complexity = calculate_model_complexity();
    std::cout << "Model complexity score: " << model_complexity << std::endl;
    
    switch (config_.mode) {
        case RWKV_EMBEDDING_MODE_FIXED:
            // Use fixed dimensions as specified
            break;
            
        case RWKV_EMBEDDING_MODE_ADAPTIVE: {
            // Adapt projection dimensions based on model size
            float complexity_factor = std::log1f(model_complexity) / std::log1f(1000.0f);
            
            // Scale projection dimensions
            config_.min_proj_dim = std::max(4, (int)(8 * complexity_factor * config_.proj_dim_scale));
            config_.max_proj_dim = std::max(16, (int)(32 * complexity_factor * config_.proj_dim_scale));
            
            // Adapt embedding dimension
            int optimal_dim = estimate_optimal_embedding_dim();
            config_.embedding_dim = std::max(256, std::min(2048, optimal_dim));
            
            break;
        }
        
        case RWKV_EMBEDDING_MODE_PROPORTIONAL: {
            // Make dimensions proportional to model parameters
            float param_factor = std::cbrtf(model_info_.parameter_count / 1e9f); // Cube root of billions
            
            config_.min_proj_dim = std::max(4, (int)(6 * param_factor * config_.proj_dim_scale));
            config_.max_proj_dim = std::max(16, (int)(48 * param_factor * config_.proj_dim_scale));
            
            // Proportional embedding dimension
            config_.embedding_dim = std::max(256, std::min(4096, (int)(768 * param_factor)));
            
            break;
        }
    }
    
    // Calculate total projection dimension
    total_proj_dim_ = 0;
    for (int l = 0; l < config_.n_layers; ++l) {
        for (int h = 0; h < config_.n_heads; ++h) {
            total_proj_dim_ += get_head_projection_dim(l, h);
        }
    }
    
    std::cout << "Adaptive dimensions calculated:" << std::endl;
    std::cout << "  Min proj dim: " << config_.min_proj_dim << std::endl;
    std::cout << "  Max proj dim: " << config_.max_proj_dim << std::endl;
    std::cout << "  Embedding dim: " << config_.embedding_dim << std::endl;
    std::cout << "  Total proj dim: " << total_proj_dim_ << std::endl;
}

float rwkv_embedding_adapter_scalable::calculate_model_complexity() const {
    // Calculate a complexity score based on model dimensions
    float layer_factor = std::log1f(config_.n_layers);
    float head_factor = std::log1f(config_.n_heads);
    float size_factor = std::log1f(config_.head_size);
    float embd_factor = std::log1f(config_.n_embd);
    
    return layer_factor * head_factor * size_factor * embd_factor;
}

int rwkv_embedding_adapter_scalable::estimate_optimal_embedding_dim() const {
    // Estimate optimal embedding dimension based on model complexity
    float complexity = calculate_model_complexity();
    
    // Base dimension scales with complexity
    int base_dim = (int)(256 * std::sqrt(complexity));
    
    // Adjust for specific model characteristics
    if (config_.n_layers > 32) {
        base_dim = (int)(base_dim * 1.2f); // Deep models need more dimensions
    }
    if (config_.n_heads > 32) {
        base_dim = (int)(base_dim * 1.1f); // Wide models need more dimensions
    }
    
    return std::max(128, std::min(2048, base_dim));
}

void rwkv_embedding_adapter_scalable::calculate_memory_requirements() {
    // Calculate parameter count
    param_count_ = 0;
    
    // Head projections
    for (int l = 0; l < config_.n_layers; ++l) {
        for (int h = 0; h < config_.n_heads; ++h) {
            int proj_dim = get_head_projection_dim(l, h);
            param_count_ += config_.head_size * config_.head_size * proj_dim;
            param_count_ += proj_dim * 2; // LayerNorm
        }
    }
    
    // Final projection
    param_count_ += total_proj_dim_ * config_.embedding_dim;
    param_count_ += config_.embedding_dim * 2; // LayerNorm
    
    // Residual projection (if enabled)
    if (config_.use_residual_connections) {
        param_count_ += config_.n_embd * config_.embedding_dim;
    }
    
    // Calculate memory usage (parameters + activations)
    memory_usage_ = param_count_ * sizeof(float); // Parameters
    
    // Add activation memory (rough estimate)
    memory_usage_ += total_proj_dim_ * sizeof(float); // Intermediate activations
    memory_usage_ += config_.embedding_dim * sizeof(float); // Final embedding
    
    // Add batch processing memory
    memory_usage_ *= config_.batch_size;
    
    // Add safety margin
    memory_usage_ = (size_t)(memory_usage_ * 1.2f);
}

bool rwkv_embedding_adapter_scalable::validate_configuration() const {
    if (config_.n_layers <= 0 || config_.n_heads <= 0 || config_.head_size <= 0) {
        std::cerr << "Invalid model dimensions" << std::endl;
        return false;
    }
    
    if (config_.min_proj_dim <= 0 || config_.max_proj_dim <= 0 || 
        config_.min_proj_dim > config_.max_proj_dim) {
        std::cerr << "Invalid projection dimensions" << std::endl;
        return false;
    }
    
    if (config_.embedding_dim <= 0) {
        std::cerr << "Invalid embedding dimension" << std::endl;
        return false;
    }
    
    if (!validate_memory_constraints()) {
        std::cerr << "Memory constraints not satisfied" << std::endl;
        return false;
    }
    
    return true;
}

bool rwkv_embedding_adapter_scalable::validate_memory_constraints() const {
    calculate_memory_requirements();
    
    size_t max_memory_bytes = config_.max_memory_mb * 1024 * 1024;
    if (memory_usage_ > max_memory_bytes) {
        std::cerr << "Memory usage " << (memory_usage_ / (1024*1024)) 
                  << " MB exceeds limit " << config_.max_memory_mb << " MB" << std::endl;
        return false;
    }
    
    return true;
}

bool rwkv_embedding_adapter_scalable::initialize(ggml_backend_t backend) {
    backend_ = backend;
    
    // Final memory calculation
    calculate_memory_requirements();
    
    if (!validate_memory_constraints()) {
        std::cerr << "Memory constraints validation failed" << std::endl;
        return false;
    }
    
    // Create parameter context
    size_t param_size = memory_usage_;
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
    
    // Create parameters
    if (config_.enable_layer_grouping) {
        create_grouped_parameters(param_ctx);
    } else {
        create_parameters(param_ctx);
    }
    
    // Optimize parameter layout
    optimize_parameter_layout();
    
    // Allocate parameters on backend
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(param_ctx, backend_);
    if (!buf) {
        std::cerr << "Failed to allocate parameter tensors" << std::endl;
        ggml_free(param_ctx);
        return false;
    }
    
    // Initialize parameters
    initialize_parameters(param_ctx);
    
    ggml_free(param_ctx);
    return true;
}

void rwkv_embedding_adapter_scalable::create_parameters(ggml_context* ctx) {
    head_projections_.clear();
    head_ln_weights_.clear();
    head_ln_biases_.clear();
    
    // Create head-specific parameters
    for (int l = 0; l < config_.n_layers; ++l) {
        for (int h = 0; h < config_.n_heads; ++h) {
            int head_idx = l * config_.n_heads + h;
            int proj_dim = get_head_projection_dim(l, h);
            
            // Projection matrix
            ggml_tensor* proj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 
                                                  config_.head_size * config_.head_size, 
                                                  proj_dim);
            ggml_format_name(proj, "head_proj_l%d_h%d", l, h);
            head_projections_.push_back(proj);
            
            // LayerNorm
            ggml_tensor* ln_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, proj_dim);
            ggml_format_name(ln_w, "head_ln_w_l%d_h%d", l, h);
            head_ln_weights_.push_back(ln_w);
            
            ggml_tensor* ln_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, proj_dim);
            ggml_format_name(ln_b, "head_ln_b_l%d_h%d", l, h);
            head_ln_biases_.push_back(ln_b);
        }
    }
    
    // Final projection
    final_projection_ = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, total_proj_dim_, config_.embedding_dim);
    ggml_format_name(final_projection_, "final_proj");
    
    final_ln_weight_ = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config_.embedding_dim);
    ggml_format_name(final_ln_weight_, "final_ln_w");
    
    final_ln_bias_ = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config_.embedding_dim);
    ggml_format_name(final_ln_bias_, "final_ln_b");
    
    // Residual projection (if enabled)
    if (config_.use_residual_connections) {
        residual_projection_ = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 
                                                  config_.n_embd, config_.embedding_dim);
        ggml_format_name(residual_projection_, "residual_proj");
    }
}

void rwkv_embedding_adapter_scalable::initialize_parameters(ggml_context* ctx) {
    // Initialize parameters with appropriate distributions
    std::vector<float> random_data;
    
    // Initialize head projections
    for (size_t i = 0; i < head_projections_.size(); ++i) {
        ggml_tensor* proj = head_projections_[i];
        size_t nelements = ggml_nelements(proj);
        
        random_data.resize(nelements);
        for (size_t j = 0; j < nelements; ++j) {
            // Xavier initialization
            float scale = std::sqrt(2.0f / (config_.head_size * config_.head_size + get_head_projection_dim(i / config_.n_heads, i % config_.n_heads)));
            random_data[j] = ((float)rand() / RAND_MAX - 0.5f) * 2 * scale;
        }
        ggml_set_tensor(proj, random_data.data());
    }
    
    // Initialize LayerNorm parameters
    for (size_t i = 0; i < head_ln_weights_.size(); ++i) {
        // LayerNorm weights initialized to 1
        std::vector<float> ones(ggml_nelements(head_ln_weights_[i]), 1.0f);
        ggml_set_tensor(head_ln_weights_[i], ones.data());
        
        // LayerNorm biases initialized to 0
        std::vector<float> zeros(ggml_nelements(head_ln_biases_[i]), 0.0f);
        ggml_set_tensor(head_ln_biases_[i], zeros.data());
    }
    
    // Initialize final projection
    size_t final_proj_size = ggml_nelements(final_projection_);
    random_data.resize(final_proj_size);
    float final_scale = std::sqrt(2.0f / (total_proj_dim_ + config_.embedding_dim));
    for (size_t i = 0; i < final_proj_size; ++i) {
        random_data[i] = ((float)rand() / RAND_MAX - 0.5f) * 2 * final_scale;
    }
    ggml_set_tensor(final_projection_, random_data.data());
    
    // Initialize final LayerNorm
    std::vector<float> ones(ggml_nelements(final_ln_weight_), 1.0f);
    ggml_set_tensor(final_ln_weight_, ones.data());
    
    std::vector<float> zeros(ggml_nelements(final_ln_bias_), 0.0f);
    ggml_set_tensor(final_ln_bias_, zeros.data());
}

int rwkv_embedding_adapter_scalable::get_head_projection_dim(int layer_idx, int head_idx) const {
    float ratio = (float)layer_idx / (config_.n_layers - 1);
    int dim = config_.min_proj_dim + (int)(ratio * (config_.max_proj_dim - config_.min_proj_dim));
    return dim;
}

ggml_tensor* rwkv_embedding_adapter_scalable::apply_layer_norm(ggml_context* ctx, ggml_tensor* input, 
                                                              ggml_tensor* weight, ggml_tensor* bias) {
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

ggml_tensor* rwkv_embedding_adapter_scalable::apply_head_projection(ggml_context* ctx, ggml_tensor* head_state, int head_idx) {
    ggml_tensor* proj = ggml_mul_mat(ctx, head_projections_[head_idx], head_state);
    ggml_tensor* normalized = apply_layer_norm(ctx, proj, 
                                               head_ln_weights_[head_idx], 
                                               head_ln_biases_[head_idx]);
    return normalized;
}

ggml_tensor* rwkv_embedding_adapter_scalable::extract_embedding(ggml_context* ctx, ggml_tensor* state) {
    // Check if we need chunked processing for memory efficiency
    if (memory_usage_ > config_.max_memory_mb * 1024 * 1024 * 0.8) {
        return extract_embedding_streaming(ctx, state);
    }
    
    std::vector<ggml_tensor*> head_outputs;
    
    // Process each head
    for (int l = 0; l < config_.n_layers; ++l) {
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
    }
    
    // Concatenate
    ggml_tensor* concatenated = ggml_concat(ctx, head_outputs.data(), head_outputs.size());
    
    // Final projection
    ggml_tensor* final_proj = ggml_mul_mat(ctx, final_projection_, concatenated);
    
    // Add residual connection if enabled
    if (config_.use_residual_connections) {
        // Extract original embedding (simplified)
        ggml_tensor* residual = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config_.n_embd);
        ggml_tensor* residual_proj = ggml_mul_mat(ctx, residual_projection_, residual);
        final_proj = ggml_add(ctx, final_proj, residual_proj);
    }
    
    // Final LayerNorm
    ggml_tensor* embedding = apply_layer_norm(ctx, final_proj, final_ln_weight_, final_ln_bias_);
    
    return embedding;
}

ggml_tensor* rwkv_embedding_adapter_scalable::extract_embedding_streaming(ggml_context* ctx, ggml_tensor* state, int chunk_size) {
    if (chunk_size == 0) {
        // Calculate optimal chunk size based on memory constraints
        auto chunks = calculate_optimal_chunks(total_heads_, config_.max_memory_mb * 1024 * 1024 / 2);
        chunk_size = chunks[0]; // Use first chunk size as default
    }
    
    std::vector<ggml_tensor*> chunk_outputs;
    
    // Process heads in chunks
    for (int start_head = 0; start_head < total_heads_; start_head += chunk_size) {
        int end_head = std::min(start_head + chunk_size, total_heads_);
        
        ggml_tensor* chunk_embedding = extract_embedding_chunked(ctx, state, start_head, end_head);
        chunk_outputs.push_back(chunk_embedding);
    }
    
    // Combine chunk results
    ggml_tensor* combined = ggml_concat(ctx, chunk_outputs.data(), chunk_outputs.size());
    
    // Final projection and LayerNorm
    ggml_tensor* final_proj = ggml_mul_mat(ctx, final_projection_, combined);
    ggml_tensor* embedding = apply_layer_norm(ctx, final_proj, final_ln_weight_, final_ln_bias_);
    
    return embedding;
}

ggml_tensor* rwkv_embedding_adapter_scalable::extract_embedding_chunked(ggml_context* ctx, ggml_tensor* state, 
                                                                        int start_head, int end_head) {
    std::vector<ggml_tensor*> head_outputs;
    
    for (int head_idx = start_head; head_idx < end_head; ++head_idx) {
        int layer_idx = head_idx / config_.n_heads;
        int head_in_layer = head_idx % config_.n_heads;
        
        // Extract head state
        ggml_tensor* head_state = ggml_view_1d(ctx, state, 
                                               config_.head_size * config_.head_size,
                                               head_idx * config_.head_size * config_.head_size * sizeof(float));
        
        // Apply projection
        ggml_tensor* head_output = apply_head_projection(ctx, head_state, head_idx);
        head_outputs.push_back(head_output);
    }
    
    return ggml_concat(ctx, head_outputs.data(), head_outputs.size());
}

std::vector<int> rwkv_embedding_adapter_scalable::calculate_optimal_chunks(int total_heads, size_t memory_limit) const {
    std::vector<int> chunks;
    
    // Estimate memory per head
    size_t memory_per_head = (config_.head_size * config_.head_size * config_.max_proj_dim + 
                             config_.max_proj_dim * 2) * sizeof(float);
    
    // Calculate how many heads we can process in one chunk
    int heads_per_chunk = std::max(1, (int)(memory_limit / memory_per_head));
    
    for (int start = 0; start < total_heads; start += heads_per_chunk) {
        chunks.push_back(std::min(heads_per_chunk, total_heads - start));
    }
    
    return chunks;
}

rwkv_embedding_batch rwkv_embedding_adapter_scalable::extract_embeddings_batch(ggml_context* ctx, const std::vector<ggml_tensor*>& states) {
    rwkv_embedding_batch batch;
    batch.states = states;
    batch.embeddings.resize(states.size());
    batch.success.resize(states.size(), false);
    batch.errors.resize(states.size());
    
    for (size_t i = 0; i < states.size(); ++i) {
        try {
            ggml_tensor* embedding = extract_embedding(ctx, states[i]);
            if (embedding) {
                // Convert tensor to vector
                batch.embeddings[i].resize(ggml_nelements(embedding));
                const float* data = (const float*)embedding->data;
                std::copy(data, data + ggml_nelements(embedding), batch.embeddings[i].begin());
                batch.success[i] = true;
            } else {
                batch.errors[i] = "Failed to extract embedding";
            }
        } catch (const std::exception& e) {
            batch.errors[i] = std::string("Exception: ") + e.what();
        }
    }
    
    return batch;
}

void rwkv_embedding_adapter_scalable::optimize_parameter_layout() {
    // This could implement parameter layout optimizations
    // For now, it's a placeholder for future optimizations
    std::cout << "Optimizing parameter layout for " << param_count_ << " parameters" << std::endl;
}

// Factory functions
std::unique_ptr<rwkv_embedding_adapter_scalable> create_scalable_rwkv_embedding_adapter(
    const llama_model& model, 
    const rwkv_embedding_config& config) {
    
    auto adapter = std::make_unique<rwkv_embedding_adapter_scalable>(config);
    
    if (!adapter->configure_from_model(model)) {
        return nullptr;
    }
    
    return adapter;
}

std::unique_ptr<rwkv_embedding_adapter_scalable> create_auto_configured_adapter(
    const llama_model& model,
    int target_embedding_dim,
    size_t max_memory_mb) {
    
    rwkv_embedding_config config;
    config.embedding_dim = target_embedding_dim;
    config.max_memory_mb = max_memory_mb;
    config.mode = RWKV_EMBEDDING_MODE_ADAPTIVE;
    
    return create_scalable_rwkv_embedding_adapter(model, config);
}

rwkv_model_info extract_rwkv_model_info(const llama_model& model) {
    rwkv_model_info info;
    info.architecture = llm_arch_name(model.arch);
    info.n_layers = model.hparams.n_layer;
    info.n_heads = model.hparams.n_head;
    info.head_size = model.hparams.wkv_head_size;
    info.n_embd = model.hparams.n_embd;
    info.is_recurrent = llm_arch_is_recurrent(model.arch);
    info.state_size = info.n_layers * info.n_heads * info.head_size * info.head_size;
    
    return info;
}

rwkv_embedding_config create_adaptive_config(const rwkv_model_info& info, int target_embedding_dim) {
    rwkv_embedding_config config;
    config.n_layers = info.n_layers;
    config.n_heads = info.n_heads;
    config.head_size = info.head_size;
    config.n_embd = info.n_embd;
    config.embedding_dim = target_embedding_dim;
    config.mode = RWKV_EMBEDDING_MODE_ADAPTIVE;
    
    return config;
}

bool validate_rwkv_compatibility(const llama_model& model) {
    return llm_arch_is_recurrent(model.arch) && model.hparams.wkv_head_size > 0;
}

bool rwkv_embedding_adapter_scalable::save_weights(const std::string& path) {
    // TODO: Implement weight saving
    std::cout << "Save weights not yet implemented" << std::endl;
    return false;
}

bool rwkv_embedding_adapter_scalable::load_weights(const std::string& path) {
    // TODO: Implement weight loading
    std::cout << "Load weights not yet implemented" << std::endl;
    return false;
}

bool rwkv_embedding_adapter_scalable::configure(const rwkv_embedding_config& config) {
    config_ = config;
    return validate_configuration();
}

bool rwkv_embedding_adapter_scalable::configure_from_info(const rwkv_model_info& info) {
    model_info_ = info;
    config_.n_layers = info.n_layers;
    config_.n_heads = info.n_heads;
    config_.head_size = info.head_size;
    config_.n_embd = info.n_embd;
    total_heads_ = config_.n_layers * config_.n_heads;
    
    calculate_adaptive_dimensions();
    return validate_configuration();
}

void rwkv_embedding_adapter_scalable::create_grouped_parameters(ggml_context* ctx) {
    // TODO: Implement grouped parameter creation
    create_parameters(ctx); // Fallback to regular parameters
}

ggml_tensor* rwkv_embedding_adapter_scalable::apply_group_projection(ggml_context* ctx, ggml_tensor* group_state, int group_idx) {
    // TODO: Implement grouped projection
    return group_state; // Placeholder
}

int rwkv_embedding_adapter_scalable::get_group_projection_dim(int group_idx) const {
    // TODO: Implement grouped projection dimension calculation
    return config_.min_proj_dim; // Placeholder
}

bool rwkv_embedding_adapter_scalable::is_compatible_with_model(const llama_model& model) const {
    return validate_rwkv_compatibility(model) &&
           model.hparams.n_layer == config_.n_layers &&
           model.hparams.n_head == config_.n_heads &&
           model.hparams.wkv_head_size == config_.head_size;
}