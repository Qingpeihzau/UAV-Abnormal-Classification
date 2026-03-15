"""
T-SNE 可视化 - DeepWalk 嵌入分析

此脚本使用 T-SNE 对 DeepWalk 生成的嵌入进行可视化分析。
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import os

def visualize_tsne():
    """T-SNE 可视化"""
    
    # 加载嵌入数据
    embedding_file = 'data/embeddings/UAV/UAV_graph_embedding.txt'
    
    if not os.path.exists(embedding_file):
        print(f"警告：{embedding_file} 不存在")
        print("使用模拟数据进行演示...")
        # 生成模拟数据
        np.random.seed(42)
        embeddings = np.random.rand(500, 128)
        labels = np.random.randint(0, 8, 500)
    else:
        # 加载实际嵌入
        embeddings = np.loadtxt(embedding_file)
        # 加载对应的标签
        label_file = 'data/raw/Label.csv'
        labels_df = pd.read_csv(label_file, encoding='utf-8')
        labels = labels_df['ICAO'].values
    
    print(f"嵌入形状：{embeddings.shape}")
    
    # T-SNE 降维
    print("运行 T-SNE 降维...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    print(f"T-SNE 后形状：{embeddings_2d.shape}")
    
    # 创建可视化
    plt.figure(figsize=(12, 10))
    
    # 根据标签着色
    scatter = plt.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=labels,
        cmap='viridis',
        alpha=0.6,
        s=50
    )
    
    plt.colorbar(scatter, label='Risk Category')
    plt.title('T-SNE Visualization of DeepWalk Embeddings', fontsize=16)
    plt.xlabel('T-SNE Component 1', fontsize=12)
    plt.ylabel('T-SNE Component 2', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 保存图片
    output_dir = 'notebooks/figures'
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'tsne_visualization.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"T-SNE 可视化已保存到：{output_file}")
    
    plt.show()

if __name__ == '__main__':
    visualize_tsne()
