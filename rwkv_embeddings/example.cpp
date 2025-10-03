#include "rwkv_embedding_extractor.h"
#include <iostream>
#include <vector>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <rwkv_model_path>" << std::endl;
        return 1;
    }
    
    std::string model_path = argv[1];
    
    std::cout << "RWKV Embedding Extraction Example" << std::endl;
    std::cout << "Model path: " << model_path << std::endl;
    
    // Create extractor
    rwkv_embedding_extractor extractor(model_path);
    
    // Initialize with default config
    rwkv_embedding_config config;
    config.n_layers = 24;
    config.n_heads = 16;
    config.head_size = 64;
    config.embedding_dim = 768;
    
    if (!extractor.initialize(config)) {
        std::cerr << "Failed to initialize extractor" << std::endl;
        return 1;
    }
    
    // Test texts
    std::vector<std::string> test_texts = {
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "RWKV is a recurrent architecture for language modeling.",
        "Embeddings capture semantic meaning from text."
    };
    
    // Extract embeddings for each test text
    for (size_t i = 0; i < test_texts.size(); ++i) {
        std::cout << "\n--- Extracting embedding for text " << (i + 1) << " ---" << std::endl;
        std::cout << "Text: \"" << test_texts[i] << "\"" << std::endl;
        
        auto result = extractor.extract_from_text(test_texts[i]);
        
        if (result.success) {
            std::cout << "Embedding dimension: " << result.embedding_dim << std::endl;
            std::cout << "First 10 values: [";
            for (int j = 0; j < std::min(10, result.embedding_dim); ++j) {
                std::cout << result.embedding[j];
                if (j < std::min(9, result.embedding_dim - 1)) {
                    std::cout << ", ";
                }
            }
            std::cout << "]" << std::endl;
            
            // Calculate some basic statistics
            float sum = 0.0f;
            float min_val = result.embedding[0];
            float max_val = result.embedding[0];
            
            for (float val : result.embedding) {
                sum += val;
                min_val = std::min(min_val, val);
                max_val = std::max(max_val, val);
            }
            
            float mean = sum / result.embedding_dim;
            std::cout << "Statistics: mean=" << mean 
                      << ", min=" << min_val 
                      << ", max=" << max_val << std::endl;
        } else {
            std::cerr << "Failed to extract embedding: " << result.error_message << std::endl;
        }
    }
    
    std::cout << "\n--- Model Information ---" << std::endl;
    std::cout << extractor.get_model_info() << std::endl;
    
    return 0;
}