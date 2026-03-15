"""
将 Abnormal CSV 数据转换为 TXT 嵌入格式

此脚本用于将处理后的 Abnormal 数据转换为 DeepWalk 等算法所需的 TXT 格式。
"""

import pandas as pd
import os

def transfer_abnormal_csv_to_txt():
    """转换 Abnormal CSV 到 TXT 格式"""
    
    input_file = 'data/processed/Abnormal_嵌入前.csv'
    output_dir = 'data/embeddings/Abnormal'
    
    if not os.path.exists(input_file):
        print(f"错误：{input_file} 不存在")
        return
    
    df = pd.read_csv(input_file, encoding='utf-8')
    print(f"读取 Abnormal 数据：{df.shape}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 将数据转换为 DeepWalk 所需的格式
    output_file = os.path.join(output_dir, 'Abnormal_graph.txt')
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for idx, row in df.iterrows():
            node_id = row.get('ID', idx)
            neighbors = ' '.join(map(str, row.dropna().values[1:]))
            f.write(f"{node_id} {neighbors}\n")
    
    print(f"Abnormal 图数据已保存到：{output_file}")

if __name__ == '__main__':
    transfer_abnormal_csv_to_txt()
