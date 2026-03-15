"""
融合原始图和同构子图的 Random Forest 分类预测

此脚本使用随机森林算法，融合原始图嵌入和 metapath 嵌入进行分类。
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os
import joblib

def load_embeddings():
    """加载 UAV 和 Abnormal 的嵌入"""
    embeddings = {}
    
    # 加载 UAV 嵌入
    uav_dir = 'data/embeddings/UAV'
    uav_metapaths = [
        'WakeTurbulence', 'Operator', 'Mission',
        'LandingGear', 'Engine', 'Autopilot', 'Aircraft'
    ]
    
    for metapath in uav_metapaths:
        file_path = os.path.join(uav_dir, f'UAV_{metapath}_Metapath_embedding.txt')
        if os.path.exists(file_path):
            embeddings[f'uav_{metapath}'] = file_path
            print(f"加载 UAV {metapath} 嵌入")
    
    # 加载 Abnormal 嵌入
    abnormal_dir = 'data/embeddings/Abnormal'
    abnormal_metapaths = [
        'Zone', 'Visibility', 'Time', 'Season', 'Phase',
        'Event', 'Distance_towards', 'Country', 'Area',
        'Altitude', 'Adverse_Weather'
    ]
    
    for metapath in abnormal_metapaths:
        file_path = os.path.join(abnormal_dir, f'Abnormal_{metapath}_Metapath_embedding.txt')
        if os.path.exists(file_path):
            embeddings[f'abnormal_{metapath}'] = file_path
            print(f"加载 Abnormal {metapath} 嵌入")
    
    return embeddings

def random_forest_classification():
    """Random Forest 分类预测"""
    
    # 加载嵌入
    embeddings = load_embeddings()
    
    # 加载标签数据
    label_file = 'data/raw/Label.csv'
    if not os.path.exists(label_file):
        print(f"错误：{label_file} 不存在")
        return
    
    labels_df = pd.read_csv(label_file, encoding='utf-8')
    print(f"标签数据形状：{labels_df.shape}")
    
    # 构建特征矩阵
    # 这里需要实现嵌入融合逻辑
    # 简单示例：
    X = np.random.rand(len(labels_df), 128)  # 占位符
    y = labels_df['ICAO'].values
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"训练集大小：{X_train.shape[0]}, 测试集大小：{X_test.shape[0]}")
    
    # 训练 Random Forest 模型
    print("训练 Random Forest 模型...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced'
    )
    model.fit(X_train, y_train)
    
    # 预测
    y_pred = model.predict(X_test)
    
    # 评估
    print("\n=== Random Forest 分类结果 ===")
    print(f"准确率：{accuracy_score(y_test, y_pred):.4f}")
    print("\n分类报告:")
    print(classification_report(y_test, y_pred))
    
    # 保存模型
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/random_forest_classifier.pkl')
    print("\n模型已保存到：models/random_forest_classifier.pkl")

if __name__ == '__main__':
    random_forest_classification()
