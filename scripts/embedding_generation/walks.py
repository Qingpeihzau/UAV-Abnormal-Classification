"""
随机游走生成

此脚本用于在图上执行随机游走，为 DeepWalk 算法生成节点序列。
"""

import random
import networkx as nx
from collections import defaultdict

class RandomWalker:
    """随机游走器"""
    
    def __init__(self, graph, walk_length=80, num_walks=10):
        self.graph = graph
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.walks = []
    
    def generate_walks(self):
        """生成随机游走序列"""
        nodes = list(self.graph.nodes())
        print(f"开始生成随机游走：{len(nodes)} 节点，{self.num_walks} 次游走/节点，长度={self.walk_length}")
        
        for i, node in enumerate(nodes):
            if i % 1000 == 0:
                print(f"进度：{i}/{len(nodes)}")
            
            for _ in range(self.num_walks):
                walk = self._random_walk(node)
                self.walks.append(walk)
        
        print(f"随机游走生成完成：共 {len(self.walks)} 条序列")
        return self.walks
    
    def _random_walk(self, start_node):
        """执行单次随机游走"""
        walk = [start_node]
        
        while len(walk) < self.walk_length:
            current = walk[-1]
            neighbors = list(self.graph.neighbors(current))
            
            if neighbors:
                next_node = random.choice(neighbors)
                walk.append(next_node)
            else:
                break
        
        return walk
    
    def save_walks(self, output_file):
        """保存游走序列到文件"""
        with open(output_file, 'w') as f:
            for walk in self.walks:
                f.write(' '.join(map(str, walk)) + '\n')
        print(f"游走序列已保存到：{output_file}")

if __name__ == '__main__':
    # 示例用法
    G = nx.karate_club_graph()
    walker = RandomWalker(G)
    walks = walker.generate_walks()
