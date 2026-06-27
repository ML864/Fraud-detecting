import os
import torch

class Config:
    deepseek_api_key = "sk-a5737425eaf3451fa92c12c5dea1447f"  # 您的真实 DeepSeek API Key
    
    # 随机种子
    seed = 42
    
    # 路径配置
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    train_path = os.path.join(project_root, "data", "raw", "train.csv")
    test_paths = {
        "original": os.path.join(project_root, "data", "raw", "test.csv"),
        "trust": os.path.join(project_root, "data", "pro", "test_trust.csv"),
        "urgency": os.path.join(project_root, "data", "pro", "test_urgency.csv"),
        "emotion": os.path.join(project_root, "data", "pro", "test_emotion.csv"),
        "hybrid": os.path.join(project_root, "data", "pro", "test_hybrid.csv")
    }
    model_save_dir = os.path.join(project_root, "models")
    results_dir = os.path.join(project_root, "results")
    
    # Transformer 超参数 (根据文档设定)
    vocab_size = 21128  # 使用 bert-base-chinese 的词表大小
    embed_dim = 256
    num_heads = 8
    num_layers = 2
    max_length = 256
    num_classes = 2
    
    # 训练超参数
    batch_size = 64
    epochs = 5
    learning_rate = 1e-4  # 自定义Transformer通常需要比预训练模型稍大的学习率
    
    # 预训练模型(BERT)配置
    hf_model_names = {
        "bert": "bert-base-chinese",
        "chinesebert": "shannonai/chinesebert-base"
    }
    bert_learning_rate = 2e-5  
    
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建必要目录
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)