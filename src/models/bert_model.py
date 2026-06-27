import torch
import torch.nn as nn
from transformers import AutoModel

class FraudBertClassifier(nn.Module):
    """
    单任务：基础 BERT / ChineseBERT 分类器
    可以通过修改 num_classes 来适配二分类(2)或多分类(如 5 或 7)
    """
    def __init__(self, model_name='bert-base-chinese', num_classes=2):
        super(FraudBertClassifier, self).__init__()
        # 加载预训练模型 (AutoModel 会输出隐藏层特征)
        # 支持传入 'bert-base-chinese' 或 'shannonai/chinesebert-base'
        self.bert = AutoModel.from_pretrained(model_name)
        
        # 获取预训练模型的输出维度 (bert-base 通常为 768)
        self.hidden_size = self.bert.config.hidden_size
        
        # 定义分类头
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        # 提取 BERT 输出特征
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # 优先使用 pooler_output (即经过一层全连接和Tanh激活的 [CLS] 向量)
        # 如果模型不包含 pooler，则手动提取第一个 token ([CLS]) 的 hidden_state
        pooled_output = outputs.pooler_output 
        if pooled_output is None:
            pooled_output = outputs.last_hidden_state[:, 0, :]
            
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        return logits


class MultiTaskBertClassifier(nn.Module):
    """
    多任务：BERT / ChineseBERT 多任务联合分类器
    可以同时预测您的所有特征：例如 二分类欺诈检测 + 7分类诈骗类型 + 5分类对话策略
    """
    def __init__(self, model_name='bert-base-chinese'):
        super(MultiTaskBertClassifier, self).__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        
        # 为不同的任务定制不同的分类头
        self.fraud_classifier = nn.Linear(self.hidden_size, 2)           # 二分类：正常/欺诈
        self.call_type_classifier = nn.Linear(self.hidden_size, 7)       # 7分类：call_type
        self.fraud_type_classifier = nn.Linear(self.hidden_size, 7)      # 7分类：fraud_type
        self.strategy_classifier = nn.Linear(self.hidden_size, 5)        # 5分类：interaction_strategy

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        pooled_output = outputs.pooler_output 
        if pooled_output is None:
            pooled_output = outputs.last_hidden_state[:, 0, :]
            
        pooled_output = self.dropout(pooled_output)
        
        # 各个任务独立输出
        fraud_logits = self.fraud_classifier(pooled_output)
        call_type_logits = self.call_type_classifier(pooled_output)
        fraud_type_logits = self.fraud_type_classifier(pooled_output)
        strategy_logits = self.strategy_classifier(pooled_output)
        
        return {
            "fraud_logits": fraud_logits,
            "call_type_logits": call_type_logits,
            "fraud_type_logits": fraud_type_logits,
            "strategy_logits": strategy_logits
        }