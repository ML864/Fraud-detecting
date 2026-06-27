import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def compute_metrics(y_true, y_pred, average_method='macro'):
    """
    计算分类评估指标。
    支持二分类以及多分类任务（例如7种 fraud_type，5种 interaction_strategy）。
    对于多分类任务，建议使用 'macro' (宏平均，不考虑样本不平衡) 
    或 'weighted' (加权平均，考虑各类别样本数量比重)。
    """
    acc = accuracy_score(y_true, y_pred)
    
    # 增加 average 参数支持多分类
    prec = precision_score(y_true, y_pred, zero_division=0, average=average_method)
    rec = recall_score(y_true, y_pred, zero_division=0, average=average_method)
    f1 = f1_score(y_true, y_pred, zero_division=0, average=average_method)
    
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1
    }

def generate_confusion_matrix(y_true, y_pred):
    """返回混淆矩阵，可用于错误分布分析（完全支持多分类场景）"""
    return confusion_matrix(y_true, y_pred)