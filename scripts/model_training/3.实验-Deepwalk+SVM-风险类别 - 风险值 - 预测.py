"""
DeepWalk + SVM 实验

此脚本结合 DeepWalk 嵌入和 SVM 分类器进行风险类别和风险值预测。
"""

import pandas as pd
import numpy as np
from sklearn import svm
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, f1_score
import os
import joblib

def deepwalk_svm_experiment():
    """DeepWalk + SVM 实验"""
    
    # 加载 DeepWalk 嵌入
    embedding_file = 'data/embeddings/deepwalk_embeddings.txt'
    label_file = 'data/raw/Label.csv'
    
    if not os.path.exists(embedding_file):
        print(f"警告：{embedding_file} 不存在")
        print("使用模拟嵌入数据进行演示...")
        np.random.seed(42)
        embeddings = np.random.rand(1000, 128)
    else:
        embeddings = np.loadtxt(embedding_file)
    
    if not os.path.exists(label_file):
        print(f"错误：{label_file} 不存在")
        return
    
    labels_df = pd.read_csv(label_file, encoding='utf-8')
    
    # 确保嵌入和标签数量匹配
    min_len = min(len(embeddings), len(labels_df))
    embeddings = embeddings[:min_len]
    labels_df = labels_df.iloc[:min_len]
    
    print(f"数据形状：嵌入={embeddings.shape}, 标签={labels_df.shape}")
    
    # 风险类别分类 (ICAO)
    X = embeddings
    y_category = labels_df['ICAO'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_category, test_size=0.2, random_state=42, stratify=y_category
    )
    
    # 训练 SVM
    model = svm.SVC(kernel='rbf', C=1.0, gamma='scale')
    model.fit(X_train, y_train)
    
    # 预测和评估
    y_pred = model.predict(X_test)
    
    print("\n=== 风险类别分类结果 ===")
    print(f"准确率：{accuracy_score(y_test, y_pred):.4f}")
    print(f"F1 分数 (macro): {f1_score(y_test, y_pred, average='macro'):.4f}")
    print(classification_report(y_test, y_pred))
    
    # 交叉验证
    cv_scores = cross_val_score(model, X, y_category, cv=5)
    print(f"\n5 折交叉验证准确率：{cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

if __name__ == '__main__':
    deepwalk_svm_experiment()
