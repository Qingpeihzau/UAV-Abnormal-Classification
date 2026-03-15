"""
将 UAV CSV 数据转换为 TXT 嵌入格式

此脚本用于将处理后的 UAV 数据转换为 DeepWalk 等算法所需的 TXT 格式。
"""

import pandas as pd
import os

def transfer_uav_csv_to_txt():
    """转换 UAV CSV 到 TXT 格式"""
    
    input_file = 'data/processed/UAV_嵌入前.csv'
    output_dir = 'data/embeddings/UAV'
    
    if not os.path.exists(input_file):
        print(f"错误：{input_file} 不存在")
        return
    
    df = pd.read_csv(input_file, encoding='utf-8')
    print(f"读取 UAV 数据：{df.shape}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 将数据转换为 DeepWalk 所需的格式
    # 每行一个节点的邻居列表
    output_file = os.path.join(output_dir, 'UAV_graph.txt')
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for idx, row in df.iterrows():
            # 根据实际数据结构调整
            node_id = row.get('ID', idx)
            neighbors = ' '.join(map(str, row.dropna().values[1:]))
            f.write(f"{node_id} {neighbors}\n")
    
    print(f"UAV 图数据已保存到：{output_file}")

if __name__ == '__main__':
    transfer_uav_csv_to_txt()
