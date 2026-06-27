import torch
import torch.nn as nn
import math

class CustomTransformerClassifier(nn.Module):
    """
    根据架构设计实现的 2层编码器、嵌入维度256的基础Transformer分类器
    """
    def __init__(self, vocab_size, embed_dim=256, num_heads=8, num_layers=2, max_length=256, num_classes=2):
        super(CustomTransformerClassifier, self).__init__()
        
        # 1. 词嵌入与位置嵌入
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        # 简单起见，使用可学习的位置嵌入
        self.pos_embedding = nn.Embedding(max_length, embed_dim) 
        
        # 2. Transformer 编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True # PyTorch 1.9+ 支持批次优先
        )
        # Transformer 编码器 (2层)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 3. 分类头
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim // 2, num_classes)
        )

    def forward(self, input_ids, attention_mask=None):
        """
        :param input_ids: [batch_size, seq_len]
        :param attention_mask: [batch_size, seq_len], 1表示真实token, 0表示padding
        """
        seq_length = input_ids.size(1)
        positions = torch.arange(0, seq_length, dtype=torch.long, device=input_ids.device)
        positions = positions.unsqueeze(0).expand_as(input_ids)
        
        # 组合嵌入 [batch_size, seq_len, embed_dim]
        embeddings = self.token_embedding(input_ids) + self.pos_embedding(positions)
        embeddings = self.dropout(embeddings)
        
        # Transformer 期望的 src_key_padding_mask 是 True 表示 padding(要忽略的), False 表示真实的 token
        if attention_mask is not None:
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None
            
        # 编码器前向传播 [batch_size, seq_len, embed_dim]
        encoded_output = self.transformer_encoder(embeddings, src_key_padding_mask=src_key_padding_mask)
        
        # 池化策略：提取 [CLS] token 的特征进行分类 (由于 batch_first=True, 取索引 0)
        cls_output = encoded_output[:, 0, :]
        
        # 分类器前向传播 [batch_size, num_classes]
        logits = self.classifier(cls_output)
        
        return logits