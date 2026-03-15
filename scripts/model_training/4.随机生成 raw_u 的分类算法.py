"""
随机生成 raw_u 的分类算法

此脚本用于实验不同的特征生成和分类方法。
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import os

def random_feature_classification():
    """随机特征分类实验"""
    
    # 加载数据
    data_file = 'data/processed/2.拆分后的文件.csv'
    
    if not os.path.exists(data_file):
        print(f"警告：{data_file} 不存在")
        print("使用模拟数据进行演示...")
        np.random.seed(42)
        X = np.random.rand(1000, 50)
        y = np.random.randint(0, 8, 1000)
    else:
        df = pd.read_csv(data_file, encoding='utf-8')
        feature_columns = [col for col in df.columns if col not in ['ID', 'ICAO', 'Y_labels']]
        X = df[feature_columns].values
        y = df['ICAO'].values
        X = np.nan_to_num(X, nan=0.0)
    
    print(f"特征矩阵形状：{X.shape}")
    
    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 比较不同分类器
    classifiers = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
    }
    
    print("\n=== 分类器比较 ===")
    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"{name}: 准确率 = {acc:.4f}")

if __name__ == '__main__':
    random_feature_classification()
