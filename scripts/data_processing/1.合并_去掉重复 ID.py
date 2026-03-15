"""
数据预处理脚本 1: 合并数据并去掉重复 ID

此脚本用于合并 UAV 和 Abnormal 数据，并去除重复的 ID 记录。
"""

import pandas as pd
import os

def merge_and_remove_duplicates():
    """合并数据并去除重复 ID"""
    
    # 读取原始数据
    uav_path = 'data/raw/UAV.csv'
    abnormal_path = 'data/raw/Abnormal.csv'
    label_path = 'data/raw/Label.csv'
    
    # 检查文件是否存在
    if not os.path.exists(uav_path):
        print(f"警告：{uav_path} 不存在")
        return
    
    if not os.path.exists(abnormal_path):
        print(f"警告：{abnormal_path} 不存在")
        return
    
    # 读取数据
    uav_df = pd.read_csv(uav_path)
    abnormal_df = pd.read_csv(abnormal_path)
    label_df = pd.read_csv(label_path)
    
    print(f"UAV 数据形状：{uav_df.shape}")
    print(f"Abnormal 数据形状：{abnormal_df.shape}")
    print(f"Label 数据形状：{label_df.shape}")
    
    # 去除重复 ID
    uav_df = uav_df.drop_duplicates(subset=['ID'], keep='first')
    abnormal_df = abnormal_df.drop_duplicates(subset=['ID'], keep='first')
    
    print(f"去重后 UAV 数据形状：{uav_df.shape}")
    print(f"去重后 Abnormal 数据形状：{abnormal_df.shape}")
    
    # 保存处理后的数据
    output_path = 'data/processed/1.处理后的文件.csv'
    os.makedirs('data/processed', exist_ok=True)
    
    # 合并数据
    merged_df = pd.merge(uav_df, abnormal_df, on='ID', how='inner')
    merged_df = pd.merge(merged_df, label_df, on='ID', how='inner')
    
    merged_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"处理后的数据已保存到：{output_path}")
    print(f"合并后数据形状：{merged_df.shape}")

if __name__ == '__main__':
    merge_and_remove_duplicates()
