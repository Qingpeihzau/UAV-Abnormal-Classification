"""
图结构定义

此脚本定义了 UAV 和 Abnormal 数据的图结构。
"""

import networkx as nx
import pandas as pd
import numpy as np

class GraphBuilder:
    """图构建器"""
    
    def __init__(self):
        self.uav_graph = nx.Graph()
        self.abnormal_graph = nx.Graph()
    
    def build_uav_graph(self, data_file):
        """构建 UAV 图"""
        if not os.path.exists(data_file):
            print(f"错误：{data_file} 不存在")
            return
        
        df = pd.read_csv(data_file, encoding='utf-8')
        
        # 添加节点和边
        for idx, row in df.iterrows():
            node_id = row.get('ID', idx)
            self.uav_graph.add_node(node_id, **row.to_dict())
        
        print(f"UAV 图构建完成：{self.uav_graph.number_of_nodes()} 节点，{self.uav_graph.number_of_edges()} 边")
    
    def build_abnormal_graph(self, data_file):
        """构建 Abnormal 图"""
        if not os.path.exists(data_file):
            print(f"错误：{data_file} 不存在")
            return
        
        df = pd.read_csv(data_file, encoding='utf-8')
        
        # 添加节点和边
        for idx, row in df.iterrows():
            node_id = row.get('ID', idx)
            self.abnormal_graph.add_node(node_id, **row.to_dict())
        
        print(f"Abnormal 图构建完成：{self.abnormal_graph.number_of_nodes()} 节点，{self.abnormal_graph.number_of_edges()} 边")

if __name__ == '__main__':
    builder = GraphBuilder()
