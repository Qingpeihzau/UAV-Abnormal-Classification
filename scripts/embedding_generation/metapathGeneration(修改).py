"""
Metapath 生成脚本

此脚本用于生成基于 metapath 的图嵌入。
"""

import pandas as pd
import numpy as np
import os
from collections import defaultdict

class MetapathGenerator:
    """Metapath 生成器"""
    
    def __init__(self, data_path='data/processed'):
        self.data_path = data_path
        self.uav_data = None
        self.abnormal_data = None
        
    def load_data(self):
        """加载处理后的数据"""
        uav_file = os.path.join(self.data_path, 'UAV_嵌入前.csv')
        abnormal_file = os.path.join(self.data_path, 'Abnormal_嵌入前.csv')
        
        if os.path.exists(uav_file):
            self.uav_data = pd.read_csv(uav_file, encoding='utf-8')
            print(f"UAV 数据加载完成：{self.uav_data.shape}")
        
        if os.path.exists(abnormal_file):
            self.abnormal_data = pd.read_csv(abnormal_file, encoding='utf-8')
            print(f"Abnormal 数据加载完成：{self.abnormal_data.shape}")
    
    def generate_uav_metapaths(self):
        """生成 UAV metapath 嵌入"""
        metapaths = [
            'WakeTurbulence', 'Operator', 'Mission',
            'LandingGear', 'Engine', 'Autopilot', 'Aircraft'
        ]
        
        output_dir = 'data/embeddings/UAV'
        os.makedirs(output_dir, exist_ok=True)
        
        for metapath in metapaths:
            output_file = os.path.join(output_dir, f'UAV_{metapath}_Metapath_embedding.txt')
            print(f"生成 UAV {metapath} metapath 嵌入...")
            # 这里需要实现具体的 metapath 生成逻辑
            # 使用 DeepWalk 或 Node2Vec 等算法
            
        print("UAV metapath 嵌入生成完成")
    
    def generate_abnormal_metapaths(self):
        """生成 Abnormal metapath 嵌入"""
        metapaths = [
            'Zone', 'Visibility', 'Time', 'Season', 'Phase',
            'Event', 'Distance_towards', 'Country', 'Area',
            'Altitude', 'Adverse_Weather'
        ]
        
        output_dir = 'data/embeddings/Abnormal'
        os.makedirs(output_dir, exist_ok=True)
        
        for metapath in metapaths:
            output_file = os.path.join(output_dir, f'Abnormal_{metapath}_Metapath_embedding.txt')
            print(f"生成 Abnormal {metapath} metapath 嵌入...")
            # 这里需要实现具体的 metapath 生成逻辑
            
        print("Abnormal metapath 嵌入生成完成")
    
    def run(self):
        """运行完整的 metapath 生成流程"""
        self.load_data()
        self.generate_uav_metapaths()
        self.generate_abnormal_metapaths()

if __name__ == '__main__':
    generator = MetapathGenerator()
    generator.run()
