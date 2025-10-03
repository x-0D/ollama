#!/usr/bin/env python3
"""
RWKV Embedding Architecture Visualization

This script creates visualizations of the proposed RWKV state-based embedding architecture.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

def create_architecture_diagram():
    """Create a diagram showing the RWKV embedding architecture."""
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(5, 9.5, 'RWKV State-Based Embedding Architecture', 
            fontsize=16, fontweight='bold', ha='center')
    
    # Input state tensor
    state_rect = Rectangle((0.5, 7.5), 2, 1, 
                           facecolor='lightblue', edgecolor='black', linewidth=2)
    ax.add_patch(state_rect)
    ax.text(1.5, 8, 'RWKV State\n(384, 4096)', ha='center', va='center', fontweight='bold')
    
    # Arrow from state to heads
    ax.arrow(2.5, 8, 0.8, 0, head_width=0.1, head_length=0.1, fc='black', ec='black')
    
    # Head processing section
    ax.text(4.5, 8.5, 'Head-Specific Processing', fontsize=12, fontweight='bold', ha='center')
    
    # Show a few example heads
    head_colors = ['lightgreen', 'lightcoral', 'lightyellow', 'lightpink']
    for i in range(4):
        y_pos = 7.5 - i * 0.8
        
        # Head state
        head_rect = Rectangle((3.5, y_pos), 1, 0.5, 
                              facecolor=head_colors[i], edgecolor='black')
        ax.add_patch(head_rect)
        ax.text(4, y_pos + 0.25, f'Head {i+1}\n(4096)', ha='center', va='center', fontsize=8)
        
        # Projection
        proj_rect = Rectangle((5, y_pos), 1, 0.5, 
                             facecolor=head_colors[i], edgecolor='black', alpha=0.7)
        ax.add_patch(proj_rect)
        
        proj_dim = [8, 12, 16, 32][i]  # Example dimensions
        ax.text(5.5, y_pos + 0.25, f'Proj\n({proj_dim}d)', ha='center', va='center', fontsize=8)
        
        # Arrow
        ax.arrow(4.5, y_pos + 0.25, 0.4, 0, head_width=0.05, head_length=0.05, fc='black', ec='black')
        ax.arrow(6, y_pos + 0.25, 0.4, 0, head_width=0.05, head_length=0.05, fc='black', ec='black')
    
    # Dots for remaining heads
    ax.text(4, 5, '...', ha='center', va='center', fontsize=20, fontweight='bold')
    
    # Concatenation
    concat_rect = Rectangle((6.5, 3.5), 1.5, 0.8, 
                           facecolor='orange', edgecolor='black', linewidth=2)
    ax.add_patch(concat_rect)
    ax.text(7.25, 3.9, 'Concatenate', ha='center', va='center', fontweight='bold')
    ax.text(7.25, 3.6, '(6144)', ha='center', va='center', fontsize=10)
    
    # Final projection
    final_rect = Rectangle((6.5, 2), 1.5, 0.8, 
                          facecolor='lightcyan', edgecolor='black', linewidth=2)
    ax.add_patch(final_rect)
    ax.text(7.25, 2.4, 'Final Linear', ha='center', va='center', fontweight='bold')
    ax.text(7.25, 2.1, '(6144 → 768)', ha='center', va='center', fontsize=10)
    
    # Output
    output_rect = Rectangle((6.5, 0.5), 1.5, 0.8, 
                           facecolor='gold', edgecolor='black', linewidth=2)
    ax.add_patch(output_rect)
    ax.text(7.25, 0.9, 'Embedding', ha='center', va='center', fontweight='bold')
    ax.text(7.25, 0.6, '(768)', ha='center', va='center', fontsize=10)
    
    # Arrows
    ax.arrow(7.25, 3.5, 0, -0.6, head_width=0.1, head_length=0.1, fc='black', ec='black')
    ax.arrow(7.25, 2, 0, -0.6, head_width=0.1, head_length=0.1, fc='black', ec='black')
    
    # Add parameter count annotation
    ax.text(8.5, 5, 'Parameter Count:', fontsize=11, fontweight='bold')
    ax.text(8.5, 4.6, '• Head projections: 25.2M', fontsize=9)
    ax.text(8.5, 4.3, '• Head LayerNorm: 12K', fontsize=9)
    ax.text(8.5, 4.0, '• Final projection: 4.7M', fontsize=9)
    ax.text(8.5, 3.7, '• Final LayerNorm: 1.5K', fontsize=9)
    ax.text(8.5, 3.3, '• Total: ~30M', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('rwkv_architecture.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_dimension_scaling_plot():
    """Create a plot showing how projection dimensions scale with layer depth."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Layer progression
    layers = np.arange(24)
    proj_dims = 8 + (layers / 23) * 24  # Linear from 8 to 32
    
    ax1.plot(layers, proj_dims, 'b-', linewidth=2, marker='o')
    ax1.fill_between(layers, proj_dims, alpha=0.3)
    ax1.set_xlabel('Layer Index')
    ax1.set_ylabel('Projection Dimension')
    ax1.set_title('Projection Dimension vs Layer Depth')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 23)
    ax1.set_ylim(0, 35)
    
    # Add annotations
    ax1.annotate('Early layers\n(local features)', xy=(2, 10), xytext=(5, 15),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=9, color='red')
    ax1.annotate('Late layers\n(abstract features)', xy=(20, 30), xytext=(15, 25),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=9, color='red')
    
    # Head distribution
    head_dims = []
    for layer in layers:
        for head in range(16):
            head_dims.append(8 + (layer / 23) * 24)
    
    ax2.hist(head_dims, bins=25, alpha=0.7, color='green', edgecolor='black')
    ax2.set_xlabel('Projection Dimension')
    ax2.set_ylabel('Number of Heads')
    ax2.set_title('Distribution of Head Projection Dimensions')
    ax2.grid(True, alpha=0.3)
    
    # Add statistics
    mean_dim = np.mean(head_dims)
    ax2.axvline(mean_dim, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_dim:.1f}')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('dimension_scaling.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_parameter_breakdown():
    """Create a pie chart showing parameter distribution."""
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    
    # Parameter counts (in millions)
    head_projs = 25.165824
    head_layernorm = 0.012288
    final_proj = 4.718592
    final_layernorm = 0.001536
    
    sizes = [head_projs, head_layernorm, final_proj, final_layernorm]
    labels = ['Head Projections', 'Head LayerNorm', 'Final Projection', 'Final LayerNorm']
    colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
    
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                                      startangle=90, textprops={'fontsize': 10})
    
    # Add parameter counts in millions
    for i, (wedge, text) in enumerate(zip(wedges, texts)):
        param_millions = sizes[i]
        text.set_text(f'{labels[i]}\n({param_millions:.1f}M params)')
    
    ax.set_title('RWKV Embedding Adapter Parameter Distribution', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('parameter_breakdown.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Generate all visualizations."""
    
    print("Generating RWKV Embedding Architecture Visualizations...")
    
    try:
        print("1. Creating architecture diagram...")
        create_architecture_diagram()
        
        print("2. Creating dimension scaling plot...")
        create_dimension_scaling_plot()
        
        print("3. Creating parameter breakdown...")
        create_parameter_breakdown()
        
        print("All visualizations saved successfully!")
        
    except ImportError as e:
        print(f"Missing required packages: {e}")
        print("Install with: pip install matplotlib seaborn numpy")
    except Exception as e:
        print(f"Error generating visualizations: {e}")

if __name__ == "__main__":
    main()