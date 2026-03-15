"""
数据预处理脚本 2: 拆分数据并去掉多值特征

此脚本用于处理多值特征，将数据拆分为适合模型训练的格式。
"""

import pandas as pd
import os

def split_and_remove_multivalue_features():
    """拆分数据并去除多值特征"""
    
    input_path = 'data/processed/1.处理后的文件.csv'
    output_path = 'data/processed/2.拆分后的文件.csv'
    
    # 检查输入文件是否存在
    if not os.path.exists(input_path):
        print(f"错误：{input_path} 不存在")
        print("请先运行 1.合并_去掉重复 ID.py")
        return
    
    # 读取数据
    df = pd.read_csv(input_path, encoding='utf-8')
    print(f"输入数据形状：{df.shape}")
    
    # 识别并处理多值特征列
    # 这里需要根据实际数据结构调整
    multivalue_columns = []
    
    for col in df.columns:
        # 检查是否包含分隔符（如逗号、分号等）
        if df[col].astype(str).str.contains('[,;|]').any():
            multivalue_columns.append(col)
            print(f"发现多值特征列：{col}")
    
    # 处理多值特征 - 拆分或移除
    # 根据具体需求选择处理方式
    for col in multivalue_columns:
        # 方法 1: 移除多值列
        # df = df.drop(columns=[col])
        
        # 方法 2: 拆分多值列为多个二元特征
        # 这里需要根据实际情况实现
        pass
    
    # 保存处理后的数据
    os.makedirs('data/processed', exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"拆分后的数据已保存到：{output_path}")
    print(f"输出数据形状：{df.shape}")

if __name__ == '__main__':
    split_and_remove_multivalue_features()
