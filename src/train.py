import os
import argparse
import torch
import torch.nn as nn
import pandas as pd
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

from src.utils.config import Config
from src.data_loader import get_dataloader
from src.models.transformer_model import CustomTransformerClassifier
from src.utils.metrics import compute_metrics

def train(model_type=None, epochs=None):
    parser = argparse.ArgumentParser(description="训练欺诈检测与策略分析模型")
    parser.add_argument('--model', type=str, default='transformer', choices=['transformer', 'bert', 'chinesebert'])
    parser.add_argument('--epochs', type=int, default=Config.epochs)
    args = parser.parse_args()

    # 支持从 __init__.py 传参覆盖命令行参数
    current_model = model_type if model_type else args.model
    current_epochs = epochs if epochs else args.epochs

    # 固定随机种子
    torch.manual_seed(Config.seed)
    
    # 实例化混合精度（AMP）加速器
    scaler = GradScaler() 
    # [响应架构文档] 增加 TensorBoard 记录器
    tb_writer = SummaryWriter(log_dir=os.path.join(Config.results_dir, f"tensorboard_{current_model}"))

    # 1. 准备Tokenizer和数据
    print("正在加载分词器和数据...")
    tokenizer_name = Config.hf_model_names.get(current_model, 'bert-base-chinese') 
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    # 启用自动化 random_split，从 train_path 划分 80% 训练集和 20% 验证集
    full_dataloader = get_dataloader(Config.train_path, tokenizer, Config.max_length, Config.batch_size, is_train=True)

    if full_dataloader is None:
        print("由于未能成功加载数据，训练终止。请检查 Config 中的 train_path。")
        return

    full_dataset = full_dataloader.dataset
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.batch_size, shuffle=False)

    print(f"数据加载与划分完成：总数据量 {len(full_dataset)} 条 -> 训练集 {train_size} 条，验证集 {val_size} 条。")

    # 2. 初始化模型
    print(f"正在初始化 {current_model} 模型...")
    if current_model == 'transformer':
        model = CustomTransformerClassifier(
            vocab_size=Config.vocab_size,
            embed_dim=Config.embed_dim,
            num_heads=Config.num_heads,
            num_layers=Config.num_layers,
            max_length=Config.max_length,
            num_classes=Config.num_classes
        )
        lr = Config.learning_rate
    else:
        # 加载 BERT 或 ChineseBERT
        model = AutoModelForSequenceClassification.from_pretrained(
            Config.hf_model_names[current_model], 
            num_labels=Config.num_classes
        )
        lr = Config.bert_learning_rate

    model.to(Config.device)
    
    # 3. 定义优化器和损失函数
    optimizer = AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = 0.0
    model_save_path = os.path.join(Config.model_save_dir, f"best_{current_model}.pth")
    log_save_path = os.path.join(Config.results_dir, f"{current_model}_training_log.csv")
    
    # 用于记录每个epoch的训练数据
    training_logs = []

    # 4. 训练与验证循环
    for epoch in range(current_epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        train_preds, train_labels = [], []
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{current_epochs} [Train]")
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(Config.device)
            attention_mask = batch['attention_mask'].to(Config.device)
            labels = batch['labels'].to(Config.device)
            
            optimizer.zero_grad()
            
            with autocast():
                if current_model == 'transformer':
                    logits = model(input_ids, attention_mask=attention_mask)
                    loss = criterion(logits, labels)
                else:
                    outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                    logits = outputs.logits
                    loss = outputs.loss
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            train_preds.extend(preds)
            train_labels.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        train_metrics = compute_metrics(train_labels, train_preds, average_method='macro')
        avg_train_loss = train_loss / len(train_loader)

        # 验证阶段
        model.eval()
        val_loss = 0
        val_preds, val_labels = [], []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{current_epochs} [Valid]"):
                input_ids = batch['input_ids'].to(Config.device)
                attention_mask = batch['attention_mask'].to(Config.device)
                labels = batch['labels'].to(Config.device)
                
                with autocast():
                    if current_model == 'transformer':
                        logits = model(input_ids, attention_mask=attention_mask)
                        loss = criterion(logits, labels)
                    else:
                        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                        logits = outputs.logits
                        loss = outputs.loss
                
                val_loss += loss.item()
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_labels.extend(labels.cpu().numpy())
                
        val_metrics = compute_metrics(val_labels, val_preds, average_method='macro')
        avg_val_loss = val_loss / len(val_loader)
        
        # 写入 TensorBoard 曲线
        tb_writer.add_scalar('Loss/Train', avg_train_loss, epoch)
        tb_writer.add_scalar('Loss/Val', avg_val_loss, epoch)
        tb_writer.add_scalar('F1/Train', train_metrics['f1'], epoch)
        tb_writer.add_scalar('F1/Val', val_metrics['f1'], epoch)

        # 打印当前 Epoch 的结果
        print(f"\n--- Epoch {epoch+1} 总结 ---")
        print(f"Train | Loss: {avg_train_loss:.4f} | F1: {train_metrics['f1']:.4f} | Acc: {train_metrics['accuracy']:.4f}")
        print(f"Valid | Loss: {avg_val_loss:.4f} | F1: {val_metrics['f1']:.4f} | Acc: {val_metrics['accuracy']:.4f}")
        
        # 记录日志
        training_logs.append({
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'train_f1': train_metrics['f1'],
            'train_acc': train_metrics['accuracy'],
            'val_loss': avg_val_loss,
            'val_f1': val_metrics['f1'],
            'val_acc': val_metrics['accuracy']
        })
        
        # 保存表现最好的模型权重
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            torch.save(model.state_dict(), model_save_path)
            print(f"新的最佳验证集 F1! 权重已保存至: {model_save_path}")

    # 5. 将所有日志保存为 CSV 文件
    pd.DataFrame(training_logs).to_csv(log_save_path, index=False)
    tb_writer.close()
    print(f"\n训练结束！完整训练日志已保存至: {log_save_path}")

if __name__ == "__main__":
    train()