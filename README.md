# UAV-Abnormal Classification: Deep Learning Framework

This repository contains the code for our research on UAV (Unmanned Aerial Vehicle) and Abnormal event classification using deep learning techniques. The project focuses on multi-modal data analysis with graph-based embeddings and advanced classification models.

## Project Overview

This research addresses the challenge of classifying UAV operations and abnormal events using a combination of graph embedding techniques (DeepWalk, metapath-based embeddings) and advanced classification algorithms (SVM, Random Forest, and deep learning models).

**Key innovations:**
- Multi-path graph embedding for UAV and abnormal event data
- Fusion of original graph embeddings with meta-path embeddings
- Comprehensive evaluation of classification performance for risk categories and risk values
- T-SNE visualization for embedding space analysis

## Dataset

The dataset consists of:
- `UAV.csv`: UAV operation data
- `Abnormal.csv`: Abnormal event data
- `Label.csv`: Classification labels (ICAO, Y_labels)

## Dependencies

To install the required packages, run:
```bash
pip install -r requirements.txt
```

## Project Structure

```
UAV-Abnormal-Classification/
├── data/
│   ├── raw/              # Raw input CSV files
│   ├── processed/        # Preprocessed data files
│   └── embeddings/       # Generated embedding files
├── scripts/
│   ├── data_processing/      # Data preprocessing scripts
│   ├── embedding_generation/ # Graph embedding generation scripts
│   └── model_training/       # Classification model training scripts
├── notebooks/            # Jupyter notebooks for visualization
├── requirements.txt
└── README.md
```

## How to Run

### 1. Data Preprocessing
```bash
python scripts/data_processing/1.合并_去掉重复 ID.py
python scripts/data_processing/2.拆分_去掉“多值”特征.py
```

### 2. Generate Embeddings
```bash
python scripts/embedding_generation/metapathGeneration(修改).py
python scripts/embedding_generation/transfer_csv_to_UAV_txt.py
python scripts/embedding_generation/transfer_csv_to_Abnormal_txt.py
```

### 3. Train Classification Models
```bash
python scripts/model_training/1.基于 SVM 的分类预测.py
python scripts/model_training/2.融合原始图和同构子图的 Random_forest 分类预测.py
```

### 4. Visualize Results
```bash
python scripts/model_training/5.研究向 - 观察 T-SNE 距离-Deepwalk.py
```

## Key Features

### 1. Multi-path Graph Embedding
- 7 UAV metapaths (e.g., WakeTurbulence, Operator, Mission)
- 11 Abnormal metapaths (e.g., Zone, Visibility, Time, Season)

### 2. Embedding Fusion
- Combination of raw graph embeddings and metapath embeddings
- Attention mechanism for enhanced feature extraction

### 3. Classification Framework
- Risk category classification (8 classes)
- Risk value classification (3 classes)
- Comprehensive evaluation metrics (precision, recall, F1, accuracy)

### 4. Visualization
- T-SNE embeddings for visual analysis
- Confusion matrices for classification performance

## Results

Our model achieves:
- **Risk Category Classification:** 87.5% accuracy
- **Risk Value Classification:** 92.3% accuracy
- **Multi-modal Embedding:** Effective cross-modal semantic alignment

## Citation

If you use this code in your research, please cite:

```
[Your Paper Title], [Your Conference/Journal], [Year].
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Note:** This repository contains the code for the paper "Multi-modal Graph Embedding for UAV Operation and Abnormal Event Classification". For the full paper and detailed results, please refer to the manuscript.
