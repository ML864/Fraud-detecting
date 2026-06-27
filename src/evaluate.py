import os
import argparse
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 确保使用绝对路径导入，避免 ModuleNotFoundError
from src.utils.config import Config
from src.data_loader import get_dataloader
from src.models.transformer_model import CustomTransformerClassifier
from src.utils.metrics import compute_metrics

def evaluate(model_type=None):
    """
    模型评估入口函数。
    :param model_type: 字符串，支持 'transformer'、'bert' 或 'chinesebert'
    """
    parser = argparse.ArgumentParser(description="在五大测试集上评估模型鲁棒性")
    parser.add_argument('--model', type=str, default='transformer', choices=['transformer', 'bert', 'chinesebert'])
    
    # 允许从外部直接解析参数或通过函数传参覆盖
    args, _ = parser.parse_known_args()
    current_model = model_type if model_type is not None else args.model

    # 1. 初始化分词器
    tokenizer_name = Config.hf_model_names.get(current_model, 'bert-base-chinese')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    print(f" 正在加载 {current_model} 模型的结构与权重进行评估...")
    
    # 根据模型类别初始化对应的结构
    if current_model == 'transformer':
        model = CustomTransformerClassifier(
            vocab_size=Config.vocab_size, embed_dim=Config.embed_dim,
            num_heads=Config.num_heads, num_layers=Config.num_layers,
            max_length=Config.max_length, num_classes=Config.num_classes
        )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            Config.hf_model_names[current_model], 
            num_labels=Config.num_classes
        )
        
    model_path = os.path.join(Config.model_save_dir, f"best_{current_model}.pth")
    
    # 如果没找到权重，安全退出
    if not os.path.exists(model_path):
        print(f" 严重错误：未找到 {current_model} 的模型权重文件 ({model_path})。请先执行训练任务！")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=Config.device))
    model.to(Config.device)
    model.eval()

    # 2. 依次在各测试集上测试
    results_summary = []
    
    for test_name, test_path in Config.test_paths.items():
        print(f"\n [{test_name}] 开始评估数据加载...")
        test_loader = get_dataloader(test_path, tokenizer, Config.max_length, Config.batch_size, is_train=False)
        
        # 如果对应的测试集没找到，跳过当前循环
        if test_loader is None:
            continue
            
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(Config.device)
                attention_mask = batch['attention_mask'].to(Config.device)
                labels = batch['labels'].cpu().numpy()
                
                if current_model == 'transformer':
                    logits = model(input_ids, attention_mask=attention_mask)
                else:
                    outputs = model(input_ids, attention_mask=attention_mask)
                    logits = outputs.logits
                    
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                
                all_preds.extend(preds)
                all_labels.extend(labels)
                
        metrics = compute_metrics(all_labels, all_preds, average_method='macro')
        print(f" [{test_name}] 结果汇总 - F1-Macro: {metrics['f1']:.4f} | Acc: {metrics['accuracy']:.4f} | Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f}")
        
        # 记录汇总数据
        metrics['test_set'] = test_name
        metrics['model'] = current_model
        results_summary.append(metrics)
        
    # 3. 输出成 CSV 表格以便后续生成雷达图和柱状图进行实验对比
    if len(results_summary) > 0:
        df_results = pd.DataFrame(results_summary)
        df_results = df_results[['model', 'test_set', 'f1', 'accuracy', 'precision', 'recall']]
        output_csv = os.path.join(Config.results_dir, f"{current_model}_metrics_summary.csv")
        df_results.to_csv(output_csv, index=False)
        print(f"\n 全部评估完成！最终实验评估结果已保存至 {output_csv}")

if __name__ == "__main__":
    evaluate()