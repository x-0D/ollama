#pragma once

#include "rwkv_embedding_adapter.h"
#include "llama.h"
#include "llama-model.h"
#include <vector>
#include <string>

//
// RWKV Embedding Extractor
// 
// High-level interface to extract embeddings from RWKV models in Ollama
//

struct rwkv_embedding_result {
    std::vector<float> embedding;    // The extracted embedding vector
    int embedding_dim;               // Dimension of the embedding
    bool success;                    // Whether extraction was successful
    std::string error_message;       // Error message if failed
};

class rwkv_embedding_extractor {
public:
    explicit rwkv_embedding_extractor(const std::string& model_path);
    ~rwkv_embedding_extractor();
    
    // Initialize the extractor
    bool initialize(const rwkv_embedding_config& config = rwkv_embedding_config{});
    
    // Extract embedding from text input
    rwkv_embedding_result extract_from_text(const std::string& text);
    
    // Extract embedding from token sequence
    rwkv_embedding_result extract_from_tokens(const std::vector<llama_token>& tokens);
    
    // Extract embedding from current model state
    rwkv_embedding_result extract_from_state();
    
    // Get model information
    std::string get_model_info() const;
    
    // Check if ready for extraction
    bool is_ready() const { return model_ != nullptr && adapter_ != nullptr; }

private:
    std::string model_path_;
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    std::unique_ptr<rwkv_embedding_adapter> adapter_;
    
    // Helper functions
    bool load_model();
    bool create_context();
    void process_tokens(const std::vector<llama_token>& tokens);
    ggml_tensor* get_current_state();
    void cleanup();
};