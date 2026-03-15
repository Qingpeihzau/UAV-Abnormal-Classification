"""
T-SNE 距离分析 - 20250303

此脚本用于分析嵌入空间中不同类别之间的 T-SNE 距离。
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from scipy.spatial.distance import cdist
import os

def analyze_tsne_distances():
    """分析 T-SNE 嵌入空间中的类别距离"""
    
    # 加载嵌入和标签
    embedding_file = 'data/embeddings/deepwalk_embeddings.txt'
    label_file = 'data/raw/Label.csv'
    
    if not os.path.exists(embedding_file):
        print(f"警告：{embedding_file} 不存在")
        np.random.seed(42)
        embeddings = np.random.rand(500, 128)
    else:
        embeddings = np.loadtxt(embedding_file)
    
    if not os.path.exists(label_file):
        print(f"错误：{label_file} 不存在")
        return
    
    labels_df = pd.read_csv(label_file, encoding='utf-8')
    labels = labels_df['ICAO'].values[:len(embeddings)]
    
    print(f"数据形状：嵌入={embeddings.shape}, 标签={len(labels)}")
    
    # T-SNE 降维
    print("运行 T-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    # 计算各类别中心
    unique_labels = np.unique(labels)
    centers = {}
    for label in unique_labels:
        mask = labels == label
        centers[label] = np.mean(embeddings_2d[mask], axis=0)
    
    # 计算类别间距离
    print("\n=== 类别间 T-SNE 距离 ===")
    center_array = np.array([centers[l] for l in unique_labels])
    distances = cdist(center_array, center_array, metric='euclidean')
    
    # 可视化距离矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(distances, annot=True, fmt='.2f', 
                xticklabels=unique_labels, yticklabels=unique_labels,
                cmap='YlOrRd')
    plt.title('Inter-class T-SNE Distance Matrix')
    plt.xlabel('Risk Category')
    plt.ylabel('Risk Category')
    
    # 保存图片
    output_dir = 'notebooks/figures'
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'tsne_distance_matrix.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"距离矩阵图已保存到：{output_file}")
    
    plt.show()

if __name__ == '__main__':
    analyze_tsne_distances()
