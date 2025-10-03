#include "rwkv_embedding_adapter_scalable.h"
#include "rwkv_embedding_extractor.h"
#include <iostream>
#include <vector>
#include <string>

void demonstrate_auto_configuration() {
    std::cout << "=== Auto-Configuration Demo ===" << std::endl;
    
    // This would normally use a real RWKV model
    // For demo purposes, we'll show the API
    
    std::cout << "With a real RWKV model, you can simply do:" << std::endl;
    std::cout << std::endl;
    
    std::cout << "// Auto-configure from model" << std::endl;
    std::cout << "auto adapter = create_scalable_rwkv_embedding_adapter(model);" << std::endl;
    std::cout << std::endl;
    
    std::cout << "// Or with specific constraints" << std::endl;
    std::cout << "auto adapter = create_auto_configured_adapter(model, 768, 2048);" << std::endl;
    std::cout << "// 768 = target embedding dimension" << std::endl;
    std::cout << "// 2048 = max memory in MB" << std::endl;
    std::cout << std::endl;
}

void demonstrate_different_model_sizes() {
    std::cout << "=== Different Model Sizes Demo ===" << std::endl;
    
    // Simulate different RWKV model configurations
    std::vector<std::tuple<std::string, int, int, int, int>> model_configs = {
        {"RWKV6-tiny", 6, 8, 32, 256},      // 6 layers, 8 heads, 32 head size, 256 embd
        {"RWKV6-small", 12, 16, 32, 512},    // 12 layers, 16 heads, 32 head size, 512 embd  
        {"RWKV6-medium", 24, 16, 64, 768},   // 24 layers, 16 heads, 64 head size, 768 embd
        {"RWKV7-large", 32, 32, 64, 1024},   // 32 layers, 32 heads, 64 head size, 1024 embd
        {"RWKV7-xlarge", 48, 64, 128, 2048}  // 48 layers, 64 heads, 128 head size, 2048 embd
    };
    
    for (const auto& [name, layers, heads, head_size, embd] : model_configs) {
        std::cout << "\n--- " << name << " ---" << std::endl;
        std::cout << "Configuration: " << layers << "L, " << heads << "H, " 
                  << head_size << " head_size, " << embd << " embd" << std::endl;
        
        // Create mock model info
        rwkv_model_info info;
        info.architecture = name;
        info.n_layers = layers;
        info.n_heads = heads;
        info.head_size = head_size;
        info.n_embd = embd;
        info.is_recurrent = true;
        info.state_size = layers * heads * head_size * head_size;
        info.parameter_count = layers * heads * head_size * embd * 4;
        
        // Test different modes
        std::vector<rwkv_embedding_mode> modes = {
            RWKV_EMBEDDING_MODE_ADAPTIVE,
            RWKV_EMBEDDING_MODE_PROPORTIONAL
        };
        
        std::vector<std::string> mode_names = {"Adaptive", "Proportional"};
        
        for (size_t i = 0; i < modes.size(); ++i) {
            rwkv_embedding_config config;
            config.mode = modes[i];
            config.max_memory_mb = 1024; // 1GB limit
            
            auto adapter = std::make_unique<rwkv_embedding_adapter_scalable>(config);
            
            if (adapter->configure_from_info(info)) {
                auto final_config = adapter->get_config();
                
                std::cout << "  " << mode_names[i] << " mode:" << std::endl;
                std::cout << "    Embedding dim: " << final_config.embedding_dim << std::endl;
                std::cout << "    Proj dims: " << final_config.min_proj_dim 
                          << " → " << final_config.max_proj_dim << std::endl;
                std::cout << "    Parameters: " << adapter->get_param_count() / 1e6f << "M" << std::endl;
                std::cout << "    Memory: " << adapter->get_memory_usage() / (1024*1024) << " MB" << std::endl;
            }
        }
    }
}

void demonstrate_memory_constraints() {
    std::cout << "\n=== Memory Constraints Demo ===" << std::endl;
    
    // Use a large model example
    rwkv_model_info large_model;
    large_model.architecture = "RWKV7-large";
    large_model.n_layers = 32;
    large_model.n_heads = 32;
    large_model.head_size = 64;
    large_model.n_embd = 1024;
    large_model.is_recurrent = true;
    large_model.state_size = 32 * 32 * 64 * 64;
    large_model.parameter_count = 32 * 32 * 64 * 1024 * 4;
    
    std::vector<size_t> memory_limits = {256, 512, 1024, 2048, 4096}; // MB
    
    std::cout << "Large model: 32L × 32H × 64 head_size" << std::endl;
    std::cout << "State size: " << large_model.state_size << " elements" << std::endl;
    std::cout << std::endl;
    
    for (size_t memory_limit : memory_limits) {
        rwkv_embedding_config config;
        config.mode = RWKV_EMBEDDING_MODE_ADAPTIVE;
        config.max_memory_mb = memory_limit;
        
        auto adapter = std::make_unique<rwkv_embedding_adapter_scalable>(config);
        
        if (adapter->configure_from_info(large_model)) {
            auto final_config = adapter->get_config();
            size_t memory_usage = adapter->get_memory_usage() / (1024 * 1024);
            
            std::cout << "Memory limit " << memory_limit << " MB:" << std::endl;
            std::cout << "  Actual usage: " << memory_usage << " MB" << std::endl;
            std::cout << "  Embedding dim: " << final_config.embedding_dim << std::endl;
            std::cout << "  Parameters: " << adapter->get_param_count() / 1e6f << "M" << std::endl;
            
            if (memory_usage <= memory_limit) {
                std::cout << "  ✅ Constraint satisfied" << std::endl;
            } else {
                std::cout << "  ❌ Constraint violated" << std::endl;
            }
        } else {
            std::cout << "Memory limit " << memory_limit << " MB: ❌ Configuration failed" << std::endl;
        }
        std::cout << std::endl;
    }
}

void demonstrate_batch_processing() {
    std::cout << "=== Batch Processing Demo ===" << std::endl;
    
    rwkv_model_info test_model;
    test_model.architecture = "RWKV6-medium";
    test_model.n_layers = 24;
    test_model.n_heads = 16;
    test_model.head_size = 64;
    test_model.n_embd = 768;
    test_model.is_recurrent = true;
    test_model.state_size = 24 * 16 * 64 * 64;
    test_model.parameter_count = 24 * 16 * 64 * 768 * 4;
    
    std::vector<int> batch_sizes = {1, 4, 8, 16};
    
    std::cout << "Model: RWKV6-medium (24L × 16H × 64 head_size)" << std::endl;
    std::cout << std::endl;
    
    for (int batch_size : batch_sizes) {
        rwkv_embedding_config config;
        config.mode = RWKV_EMBEDDING_MODE_ADAPTIVE;
        config.batch_size = batch_size;
        config.max_memory_mb = 2048;
        
        auto adapter = std::make_unique<rwkv_embedding_adapter_scalable>(config);
        
        if (adapter->configure_from_info(test_model)) {
            size_t memory_usage = adapter->get_memory_usage() / (1024 * 1024);
            
            std::cout << "Batch size " << batch_size << ":" << std::endl;
            std::cout << "  Memory usage: " << memory_usage << " MB" << std::endl;
            std::cout << "  Parameters: " << adapter->get_param_count() / 1e6f << "M" << std::endl;
            std::cout << "  Throughput: " << batch_size << " embeddings per forward pass" << std::endl;
        }
        std::cout << std::endl;
    }
}

void demonstrate_usage_patterns() {
    std::cout << "=== Usage Patterns Demo ===" << std::endl;
    
    std::cout << "1. Simple auto-configuration:" << std::endl;
    std::cout << "   auto adapter = create_scalable_rwkv_embedding_adapter(model);" << std::endl;
    std::cout << std::endl;
    
    std::cout << "2. With memory constraints:" << std::endl;
    std::cout << "   auto adapter = create_auto_configured_adapter(model, 768, 1024);" << std::endl;
    std::cout << std::endl;
    
    std::cout << "3. Custom configuration:" << std::endl;
    std::cout << "   rwkv_embedding_config config;" << std::endl;
    std::cout << "   config.mode = RWKV_EMBEDDING_MODE_PROPORTIONAL;" << std::endl;
    std::cout << "   config.embedding_dim = 1024;" << std::endl;
    std::cout << "   config.max_memory_mb = 4096;" << std::endl;
    std::cout << "   auto adapter = create_scalable_rwkv_embedding_adapter(model, config);" << std::endl;
    std::cout << std::endl;
    
    std::cout << "4. Batch processing:" << std::endl;
    std::cout << "   rwkv_embedding_batch batch = adapter->extract_embeddings_batch(ctx, states);" << std::endl;
    std::cout << "   for (size_t i = 0; i < batch.success.size(); ++i) {" << std::endl;
    std::cout << "       if (batch.success[i]) {" << std::endl;
    std::cout << "           // Use batch.embeddings[i]" << std::endl;
    std::cout << "       }" << std::endl;
    std::cout << "   }" << std::endl;
    std::cout << std::endl;
    
    std::cout << "5. Memory-efficient streaming for large models:" << std::endl;
    std::cout << "   ggml_tensor* embedding = adapter->extract_embedding_streaming(ctx, state);" << std::endl;
    std::cout << std::endl;
}

int main() {
    std::cout << "RWKV Scalable Embedding Adapter Demo" << std::endl;
    std::cout << "====================================" << std::endl;
    std::cout << std::endl;
    
    std::cout << "This demo shows how the scalable RWKV embedding adapter" << std::endl;
    std::cout << "automatically adapts to different model sizes and constraints." << std::endl;
    std::cout << std::endl;
    
    demonstrate_auto_configuration();
    demonstrate_different_model_sizes();
    demonstrate_memory_constraints();
    demonstrate_batch_processing();
    demonstrate_usage_patterns();
    
    std::cout << "=== Key Features ===" << std::endl;
    std::cout << "✅ Automatic model detection and configuration" << std::endl;
    std::cout << "✅ Handles RWKV models from tiny (millions of params) to huge (billions)" << std::endl;
    std::cout << "✅ Adaptive dimension scaling based on model complexity" << std::endl;
    std::cout << "✅ Memory constraint handling with automatic optimization" << std::endl;
    std::cout << "✅ Batch processing for improved throughput" << std::endl;
    std::cout << "✅ Streaming processing for memory-constrained environments" << std::endl;
    std::cout << "✅ Multiple configuration modes (fixed, adaptive, proportional)" << std::endl;
    std::cout << std::endl;
    
    std::cout << "The adapter is now ready for production use with any RWKV model!" << std::endl;
    
    return 0;
}