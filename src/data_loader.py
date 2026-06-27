import os
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from transformers import AutoTokenizer

class FraudDetectionDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=256):
        """
        根据数据集的 5 列特征进行高鲁棒性的自适应内容路由匹配与安全解析
        :param df: pandas DataFrame
        :param tokenizer: 分词器 (如 BertTokenizer)
        :param max_length: 截断和填充的最大长度
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 1. 统一列名格式化为小写，以便模糊匹配
        cols_lower = [str(c).lower().strip() for c in df.columns]
        
        # 2. 声明待匹配的五个关键列的指针
        text_col, strategy_col, call_col, label_col, fraud_type_col = None, None, None, None, None

        # ------------------ 步骤 A: 优先使用命名模糊匹配 ------------------
        for cand in ['specific_dialogue_content', 'text', 'content', 'dialogue', '文本', '内容']:
            if cand in cols_lower:
                text_col = df.columns[cols_lower.index(cand)]
                break

        for cand in ['interaction_strategy', 'strategy', '策略']:
            if cand in cols_lower:
                strategy_col = df.columns[cols_lower.index(cand)]
                break

        for cand in ['call_type', 'call', '通话类型']:
            if cand in cols_lower:
                call_col = df.columns[cols_lower.index(cand)]
                break

        for cand in ['is_fraud', 'label', '是否诈骗', '标签']:
            if cand in cols_lower:
                label_col = df.columns[cols_lower.index(cand)]
                break

        for cand in ['fraud_type', 'fraud', '诈骗类型']:
            if cand in cols_lower:
                fraud_type_col = df.columns[cols_lower.index(cand)]
                break

        # ------------------ 步骤 B: 内容特征抽样检测（ fallback 防御机制） ------------------
        for col in df.columns:
            # 抽样前15个非空元素的文本特征
            sample_vals = df[col].dropna().astype(str).tolist()[:15]
            if not sample_vals:
                continue
            vals_joined = " ".join(sample_vals)
            
            # 1. 对话内容列特征：包含角色关键词或平均文本极长
            if text_col is None and (any(x in vals_joined for x in ['left:', 'right:', '客服:', '客户:']) or len(vals_joined)/len(sample_vals) > 40):
                text_col = col
            # 2. 策略列特征：包含策略英文名词
            if strategy_col is None and any(x in vals_joined for x in ['Authenticity', 'Truthfulness', 'Completeness', 'Clarity', 'Relevance', 'Personalization']):
                strategy_col = col
            # 3. 通话类型列特征：包含中文通话意图名
            if call_col is None and any(x in vals_joined for x in ['咨询客服', '预约服务', '外卖服务', '打车服务', '订餐服务', '日常购物', '交通咨询']):
                call_col = col
            # 4. 诈骗类型列特征：包含具体诈骗分类名
            if fraud_type_col is None and any(x in vals_joined for x in ['客服诈骗', '银行诈骗', '钓鱼诈骗', '绑架诈骗', '投资诈骗', '身份盗窃', '彩票诈骗']):
                fraud_type_col = col
            # 5. 二分类标签列特征：值只有布尔型或二值，且不能与已确定类型的列重叠
            if label_col is None and col not in [text_col, strategy_col, call_col, fraud_type_col]:
                if all(v.lower() in ['true', 'false', '1', '0', '1.0', '0.0', 't', 'f'] for v in sample_vals):
                    label_col = col

        # ------------------ 步骤 C: 终极索引兜底（若前面全部匹配失败） ------------------
        if text_col is None:
            text_col = df.columns[0]
        if strategy_col is None and len(df.columns) >= 2:
            strategy_col = df.columns[1]
        if call_col is None and len(df.columns) >= 3:
            call_col = df.columns[2]
        if label_col is None and len(df.columns) >= 4:
            label_col = df.columns[3]
        if fraud_type_col is None and len(df.columns) >= 5:
            fraud_type_col = df.columns[4]

        # 打印清晰的自动对齐日志，确保开发阶段完全可控
        print(f" [数据列自动对齐解析成功]:")
        print(f"   =>  对话文本 [1st]: '{text_col}'")
        print(f"   =>  策略维度 [2nd]: '{strategy_col}'")
        print(f"   =>  通话类型 [3rd]: '{call_col}'")
        print(f"   =>  欺诈标签 [4th]: '{label_col}'")
        print(f"   =>  诈骗细分 [5th]: '{fraud_type_col}'\n")

        # 3. 提取文本内容
        self.texts = [self._clean_text(str(t)) for t in df[text_col].tolist()]
        
        # 4. 安全加载二分类标签
        self.labels = []
        for val in df[label_col].tolist():
            if isinstance(val, bool):
                self.labels.append(1 if val else 0)
            else:
                val_str = str(val).strip().lower()
                if val_str in ['true', '1', '1.0', 'yes', 't']:
                    self.labels.append(1)
                elif val_str in ['false', '0', '0.0', 'no', 'none', 'f']:
                    self.labels.append(0)
                else:
                    try:
                        self.labels.append(int(float(val)))
                    except (ValueError, TypeError):
                        self.labels.append(0)

        # 5. 安全加载分类元数据特征
        self.strategies = [str(x) if not pd.isna(x) else "无" for x in df[strategy_col].tolist()] if strategy_col else None
        self.call_types = [str(x) if not pd.isna(x) else "无" for x in df[call_col].tolist()] if call_col else None
        self.fraud_types = [str(x) if not pd.isna(x) else "正常" for x in df[fraud_type_col].tolist()] if fraud_type_col else None

    def _clean_text(self, text):
        """清洗和格式化多轮对话文本"""
        text = text.replace("left:", "客服:").replace("right:", "客户:")
        text = text.replace('\r', '').replace('\n', ' [SEP] ')
        return text

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        # 对文本进行 Tokenizer 编码
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }
        
        # 组装返回的分类特征
        if self.strategies is not None:
            item['strategy'] = self.strategies[idx]
        if self.call_types is not None:
            item['call_type'] = self.call_types[idx]
        if self.fraud_types is not None:
            item['fraud_type'] = self.fraud_types[idx]

        return item


def get_dataloader(data_path, tokenizer, max_length, batch_size, is_train=True):
    """读取数据文件并返回 DataLoader"""
    if not os.path.exists(data_path):
        print(f" 警告：未找到数据集文件 {data_path}，请检查文件路径！")
        return None
        
    try:
        # 首先尝试以标准 CSV 格式读取
        df = pd.read_csv(data_path)
    except Exception:
        try:
            # 如果解析失败，则尝试以 Excel 读取
            df = pd.read_excel(data_path)
        except Exception as e:
            print(f" 警告：无法解析文件 {data_path}。错误信息：{e}")
            return None
            
    print(f" 成功加载数据源: {os.path.basename(data_path)} | 样本数量: {len(df)} 行")
    print(f" 数据集包含的原始列: {list(df.columns)}")
    
    dataset = FraudDetectionDataset(df, tokenizer, max_length)
    
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=is_train,
        num_workers=0
    )
    return dataloader