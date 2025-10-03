#include "rwkv_embedding_extractor.h"
#include "llama-impl.h"
#include <iostream>
#include <sstream>

rwkv_embedding_extractor::rwkv_embedding_extractor(const std::string& model_path)
    : model_path_(model_path) {
}

rwkv_embedding_extractor::~rwkv_embedding_extractor() {
    cleanup();
}

bool rwkv_embedding_extractor::initialize(const rwkv_embedding_config& config) {
    // Load the model
    if (!load_model()) {
        return false;
    }
    
    // Check if it's a RWKV model
    if (!llm_arch_is_recurrent(model_->arch)) {
        std::cerr << "Model architecture " << llm_arch_name(model_->arch) 
                  << " is not supported (must be RWKV/Mamba)" << std::endl;
        cleanup();
        return false;
    }
    
    // Create context
    if (!create_context()) {
        cleanup();
        return false;
    }
    
    // Create adapter with auto-detection
    adapter_ = create_rwkv_embedding_adapter(*model_, config);
    if (!adapter_) {
        std::cerr << "Failed to create RWKV embedding adapter" << std::endl;
        cleanup();
        return false;
    }
    
    // Initialize with CPU backend for now
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) {
        std::cerr << "Failed to initialize CPU backend" << std::endl;
        cleanup();
        return false;
    }
    
    if (!adapter_->initialize(backend)) {
        std::cerr << "Failed to initialize adapter" << std::endl;
        ggml_backend_free(backend);
        cleanup();
        return false;
    }
    
    std::cout << "RWKV Embedding Extractor initialized successfully" << std::endl;
    std::cout << get_model_info() << std::endl;
    
    return true;
}

bool rwkv_embedding_extractor::load_model() {
    llama_model_params model_params = llama_model_default_params();
    
    model_ = llama_load_model_from_file(model_path_.c_str(), model_params);
    if (!model_) {
        std::cerr << "Failed to load model from: " << model_path_ << std::endl;
        return false;
    }
    
    return true;
}

bool rwkv_embedding_extractor::create_context() {
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 2048;  // Context size
    ctx_params.n_batch = 512; // Batch size
    
    ctx_ = llama_new_context_with_model(model_, ctx_params);
    if (!ctx_) {
        std::cerr << "Failed to create context" << std::endl;
        return false;
    }
    
    return true;
}

rwkv_embedding_result rwkv_embedding_extractor::extract_from_text(const std::string& text) {
    rwkv_embedding_result result;
    result.success = false;
    
    if (!is_ready()) {
        result.error_message = "Extractor not initialized";
        return result;
    }
    
    // Tokenize text
    std::vector<llama_token> tokens;
    tokens.resize(text.length() + 1);  // +1 for null terminator
    
    int n_tokens = llama_tokenize(model_, text.c_str(), tokens.data(), tokens.size(), true, false);
    if (n_tokens < 0) {
        result.error_message = "Failed to tokenize text";
        return result;
    }
    
    tokens.resize(n_tokens);
    
    return extract_from_tokens(tokens);
}

rwkv_embedding_result rwkv_embedding_extractor::extract_from_tokens(const std::vector<llama_token>& tokens) {
    rwkv_embedding_result result;
    result.success = false;
    
    if (!is_ready()) {
        result.error_message = "Extractor not initialized";
        return result;
    }
    
    if (tokens.empty()) {
        result.error_message = "No tokens provided";
        return result;
    }
    
    // Process tokens to update RWKV state
    process_tokens(tokens);
    
    // Extract embedding from current state
    return extract_from_state();
}

void rwkv_embedding_extractor::process_tokens(const std::vector<llama_token>& tokens) {
    // Clear any existing state
    llama_kv_cache_clear(ctx_);
    
    // Process tokens in batches
    const int batch_size = 32;
    for (size_t i = 0; i < tokens.size(); i += batch_size) {
        size_t end = std::min(i + batch_size, tokens.size());
        std::vector<llama_token> batch(tokens.begin() + i, tokens.begin() + end);
        
        // Create batch
        llama_batch batch_obj = llama_batch_init(batch.size(), 0, 1);
        for (size_t j = 0; j < batch.size(); ++j) {
            llama_batch_add(batch_obj, batch[j], i + j, {0}, false);
        }
        
        // Process batch
        llama_decode(ctx_, batch_obj);
        
        llama_batch_free(batch_obj);
    }
}

ggml_tensor* rwkv_embedding_extractor::get_current_state() {
    // Access the recurrent state from the context
    // This is a simplified approach - in practice, you'd need to access the internal state
    // through the llama context's memory system
    
    // For RWKV models, the state is stored in the recurrent memory
    auto* mem_recurrent = static_cast<llama_memory_recurrent*>(ctx_->memory.get());
    if (!mem_recurrent) {
        std::cerr << "Failed to access recurrent memory" << std::endl;
        return nullptr;
    }
    
    // Get the current state tensor
    // This is a simplified approach - you'd need to properly access the state tensors
    // from the recurrent memory system
    
    // For now, we'll create a placeholder state tensor
    // In a real implementation, you'd extract the actual RWKV state
    ggml_init_params params = {
        /*.mem_size   =*/ 1024 * 1024,  // 1MB
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    
    ggml_context* ctx = ggml_init(params);
    if (!ctx) {
        return nullptr;
    }
    
    // Create a placeholder state tensor with the correct dimensions
    int total_heads = model_->hparams.n_layer * model_->hparams.n_head;
    int head_state_size = model_->hparams.wkv_head_size * model_->hparams.wkv_head_size;
    
    ggml_tensor* state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_state_size, total_heads);
    
    // In a real implementation, you'd copy the actual state data here
    // For now, we'll fill with zeros
    std::vector<float> zeros(ggml_nelements(state), 0.0f);
    ggml_set_tensor(state, zeros.data());
    
    return state;
}

rwkv_embedding_result rwkv_embedding_extractor::extract_from_state() {
    rwkv_embedding_result result;
    result.success = false;
    
    if (!is_ready()) {
        result.error_message = "Extractor not initialized";
        return result;
    }
    
    // Get current RWKV state
    ggml_tensor* state = get_current_state();
    if (!state) {
        result.error_message = "Failed to get current state";
        return result;
    }
    
    // Create computation context
    ggml_init_params params = {
        /*.mem_size   =*/ 1024 * 1024,  // 1MB
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    
    ggml_context* ctx = ggml_init(params);
    if (!ctx) {
        result.error_message = "Failed to create computation context";
        return result;
    }
    
    // Extract embedding using adapter
    ggml_tensor* embedding_tensor = adapter_->extract_embedding(ctx, state);
    if (!embedding_tensor) {
        result.error_message = "Failed to extract embedding";
        ggml_free(ctx);
        return result;
    }
    
    // Convert tensor to vector
    result.embedding_dim = ggml_nelements(embedding_tensor);
    result.embedding.resize(result.embedding_dim);
    
    // Extract data from tensor
    const float* data = (const float*)embedding_tensor->data;
    for (int i = 0; i < result.embedding_dim; ++i) {
        result.embedding[i] = data[i];
    }
    
    result.success = true;
    
    ggml_free(ctx);
    return result;
}

std::string rwkv_embedding_extractor::get_model_info() const {
    if (!model_) {
        return "Model not loaded";
    }
    
    std::ostringstream oss;
    oss << "Model Information:" << std::endl;
    oss << "  Architecture: " << llm_arch_name(model_->arch) << std::endl;
    oss << "  Layers: " << model_->hparams.n_layer << std::endl;
    oss << "  Heads: " << model_->hparams.n_head << std::endl;
    oss << "  Head Size: " << model_->hparams.wkv_head_size << std::endl;
    oss << "  Embedding Size: " << model_->hparams.n_embd << std::endl;
    oss << "  Context Size: " << model_->hparams.n_ctx_max << std::endl;
    
    if (adapter_) {
        oss << "  Adapter Parameters: " << adapter_->get_param_count() << std::endl;
    }
    
    return oss.str();
}

void rwkv_embedding_extractor::cleanup() {
    adapter_.reset();
    
    if (ctx_) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    
    if (model_) {
        llama_free_model(model_);
        model_ = nullptr;
    }
}