"""
基于 SVM 的分类预测

此脚本使用支持向量机 (SVM) 对 UAV 和 Abnormal 数据进行分类预测。
"""

import pandas as pd
import numpy as np
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os
import joblib

def svm_classification():
    """SVM 分类预测"""
    
    # 加载数据
    data_file = 'data/processed/2.拆分后的文件.csv'
    
    if not os.path.exists(data_file):
        print(f"错误：{data_file} 不存在")
        print("请先运行数据预处理脚本")
        return
    
    df = pd.read_csv(data_file, encoding='utf-8')
    print(f"数据形状：{df.shape}")
    
    # 分离特征和标签
    # 根据实际数据结构调整
    feature_columns = [col for col in df.columns if col not in ['ID', 'ICAO', 'Y_labels']]
    X = df[feature_columns].values
    y = df['ICAO'].values  # 风险类别分类
    
    # 处理缺失值
    X = np.nan_to_num(X, nan=0.0)
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"训练集大小：{X_train.shape[0]}, 测试集大小：{X_test.shape[0]}")
    
    # 训练 SVM 模型
    print("训练 SVM 模型...")
    model = svm.SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    model.fit(X_train, y_train)
    
    # 预测
    y_pred = model.predict(X_test)
    
    # 评估
    print("\n=== SVM 分类结果 ===")
    print(f"准确率：{accuracy_score(y_test, y_pred):.4f}")
    print("\n分类报告:")
    print(classification_report(y_test, y_pred))
    print("\n混淆矩阵:")
    print(confusion_matrix(y_test, y_pred))
    
    # 保存模型
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/svm_classifier.pkl')
    print("\n模型已保存到：models/svm_classifier.pkl")

if __name__ == '__main__':
    svm_classification()
