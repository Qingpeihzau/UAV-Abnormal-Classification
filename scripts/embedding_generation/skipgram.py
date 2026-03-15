"""
Skip-gram 模型实现

此脚本实现 Skip-gram 模型，用于从随机游走序列中学习节点嵌入。
"""

import numpy as np
from gensim.models import Word2Vec
import os

class SkipGramModel:
    """Skip-gram 模型"""
    
    def __init__(self, vector_size=128, window=10, min_count=1, workers=4):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.model = None
    
    def train(self, walks, epochs=5):
        """训练 Skip-gram 模型"""
        print(f"训练 Skip-gram 模型：向量维度={self.vector_size}, 窗口大小={self.window}")
        
        # 使用 gensim 的 Word2Vec 实现 Skip-gram
        self.model = Word2Vec(
            sentences=walks,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            sg=1,  # sg=1 表示 Skip-gram
            epochs=epochs
        )
        
        print("Skip-gram 模型训练完成")
        return self.model
    
    def save_embeddings(self, output_file):
        """保存节点嵌入"""
        if self.model is None:
            print("错误：模型尚未训练")
            return
        
        # 保存词向量
        self.model.wv.save_word2vec_format(output_file, binary=False)
        print(f"嵌入已保存到：{output_file}")
    
    def get_embedding(self, node_id):
        """获取单个节点的嵌入"""
        if self.model is None:
            return None
        try:
            return self.model.wv[str(node_id)]
        except KeyError:
            return None

if __name__ == '__main__':
    # 示例用法
    walks = [['0', '1', '2', '3'], ['1', '0', '4', '5']]
    model = SkipGramModel()
    model.train(walks)
    model.save_embeddings('embeddings.txt')
