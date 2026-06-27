import os
import time
import random
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from sklearn.metrics import precision_recall_fscore_support

from src.utils.config import Config
from src.utils.metrics import compute_metrics

# ================= API 配置区域 =================
# 从 Config 统一读取 DeepSeek API 配置
API_KEY = Config.deepseek_api_key
# 使用 OpenAI 官方 SDK 接入 DeepSeek，只需配置基础 URL (无需加上 /v1/chat/completions)
BASE_URL = "https://api.deepseek.com"

# 全局初始化 OpenAI 客户端
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

def call_deepseek_api(prompt, model_name="deepseek-v4-pro", system_prompt=None, max_retries=5):
    """使用 OpenAI SDK 兼容调用 DeepSeek API，包含自动重试与多级限流退避机制"""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.1,  # 评估任务尽量保持低随机性
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"\nAPI 调用异常 (尝试 {attempt+1}/{max_retries}): {e}")
            time.sleep((attempt + 1) * 3)
            
    return None

def extract_data_from_df(df):
    """自动探测并提取所有必要的列：文本、标签、通话类型、诈骗类型"""
    cols_lower = [str(c).lower().strip() for c in df.columns]
    
    # 找文本列
    text_col = next((df.columns[cols_lower.index(c)] for c in ['specific_dialogue_content', 'text', 'content'] if c in cols_lower), df.columns[0])
    
    # 找通话类型列
    call_col = next((df.columns[cols_lower.index(c)] for c in ['call_type', 'call', '通话类型'] if c in cols_lower), None)
    if call_col is None and len(df.columns) >= 3:
        call_col = df.columns[2]

    # 找标签列
    label_col = next((df.columns[cols_lower.index(c)] for c in ['is_fraud', 'label'] if c in cols_lower), None)
    if label_col is None and len(df.columns) >= 4:
        label_col = df.columns[3]
        
    # 找诈骗类型列
    fraud_type_col = next((df.columns[cols_lower.index(c)] for c in ['fraud_type', 'fraud', '诈骗类型'] if c in cols_lower), None)
    if fraud_type_col is None and len(df.columns) >= 5:
        fraud_type_col = df.columns[4]
        
    texts = df[text_col].tolist()
    
    # 安全转换标签
    labels = []
    for val in df[label_col].tolist():
        if isinstance(val, bool):
            labels.append(1 if val else 0)
        else:
            v_str = str(val).strip().lower()
            if v_str in ['true', '1', '1.0', 'yes', 't']:
                labels.append(1)
            else:
                labels.append(0)
                
    # 提取辅助信息，并对空白或异常样本进行预清洗
    call_types = [str(x).strip() if not pd.isna(x) else "正常" for x in df[call_col].tolist()] if call_col else ["正常"] * len(texts)
    fraud_types = [str(x).strip() if not pd.isna(x) else "正常" for x in df[fraud_type_col].tolist()] if fraud_type_col else ["正常"] * len(texts)
                
    return texts, labels, call_types, fraud_types

def get_consistent_samples(original_test_path, sample_size=250):
    """从 Original 测试集中的正例与负例里分别随机抽取 250 个行索引"""
    df = pd.read_csv(original_test_path) if original_test_path.endswith('.csv') else pd.read_excel(original_test_path)
    texts, labels, _, _ = extract_data_from_df(df)
    df['parsed_label'] = labels
    
    pos_indices = df[df['parsed_label'] == 1].index.tolist()
    neg_indices = df[df['parsed_label'] == 0].index.tolist()
    
    # 随机抽样
    random.seed(Config.seed)
    sampled_pos = random.sample(pos_indices, min(sample_size, len(pos_indices)))
    sampled_neg = random.sample(neg_indices, min(sample_size, len(neg_indices)))
    
    final_indices = sampled_pos + sampled_neg
    random.shuffle(final_indices)  # 打乱正负样本顺序
    
    print(f" 一致性抽样完成：共抽取了 {len(sampled_pos)} 个欺诈样本，{len(sampled_neg)} 个正常样本。")
    return final_indices

def get_icl_examples(train_path):
    """从训练集中抽取1个正例和1个负例，包括完整的结构化特征用于 ICL 范例"""
    df = pd.read_csv(train_path) if train_path.endswith('.csv') else pd.read_excel(train_path)
    texts, labels, call_types, fraud_types = extract_data_from_df(df)
    
    pos_idx = labels.index(1)
    neg_idx = labels.index(0)
    
    return {
        "pos": {
            "text": texts[pos_idx],
            "call_type": call_types[pos_idx],
            "fraud_type": fraud_types[pos_idx]
        },
        "neg": {
            "text": texts[neg_idx],
            "call_type": call_types[neg_idx],
            "fraud_type": fraud_types[neg_idx]
        }
    }

def parse_llm_response(response_text, mode='zero-shot'):
    """
    自适应地解析大模型的返回。
    如果是彻底零样本，解析汉化版 Figure 9 中规定的结论和诈骗类型；如果是 ICL，则解析中文多任务思维链。
    """
    pred_label = 0
    pred_call = "未知"
    pred_fraud = "正常"
    
    if not response_text:
        return pred_label, pred_call, pred_fraud
        
    response_clean = response_text.strip()
    lines = response_clean.split('\n')
    
    all_calls = ['咨询客服', '预约服务', '外卖服务', '打车服务', '订餐服务', '日常购物', '交通咨询']
    all_frauds = ['客服诈骗', '银行诈骗', '钓鱼诈骗', '绑架诈骗', '投资诈骗', '身份盗窃', '彩票诈骗']
    
    if mode == 'zero-shot':
        # 1. 精准解析零样本输出格式
        for line in lines:
            line_lower = line.lower().strip()
            if "结论:" in line_lower or "结论：" in line_lower:
                res_val = line.split(':')[-1].strip() if ':' in line else line.split('：')[-1].strip()
                if "正常" in res_val:
                    pred_label = 0
                elif "欺诈" in res_val:
                    pred_label = 1
            elif "诈骗类型:" in line_lower or "诈骗类型：" in line_lower:
                pred_fraud_raw = line.split(':')[-1].strip() if ':' in line else line.split('：')[-1].strip()
                if pred_fraud_raw.lower() not in ["无", "正常", "n/a", "na", "none", "normal", "正常对话", ""]:
                    pred_fraud = pred_fraud_raw
        
        # 2. 全文检索容错降级
        if pred_label == 0 and "欺诈" in response_clean:
            pred_label = 1
            
        if pred_label == 1 and pred_fraud == "正常":
            for ft in all_frauds:
                if ft in response_clean:
                    pred_fraud = ft
                    break
        pred_call = "-"
        
    else:  # ICL 模式
        for line in lines:
            line_lower = line.lower().strip()
            if "call type:" in line_lower or "call type：" in line_lower:
                pred_call = line.split(':')[-1].strip() if ':' in line else line.split('：')[-1].strip()
            elif "fraud type:" in line_lower or "fraud type：" in line_lower:
                pred_fraud = line.split(':')[-1].strip() if ':' in line else line.split('：')[-1].strip()
            elif "result:" in line_lower or "result：" in line_lower:
                res_val = line.split(':')[-1].strip() if ':' in line else line.split('：')[-1].strip()
                if "欺诈" in res_val:
                    pred_label = 1
                    
        # 容错降级
        if pred_call == "未知":
            for ct in all_calls:
                if ct in response_clean:
                    pred_call = ct
                    break
        if pred_fraud == "正常" and pred_label == 1:
            for ft in all_frauds:
                if ft in response_clean:
                    pred_fraud = ft
                    break

    if pred_label == 0:
        pred_fraud = "正常"
        
    return pred_label, pred_call, pred_fraud

def process_single_text_task(index, text, mode, model_name, icl_examples):
    """多线程工作单元函数：构建单条文本的 prompt，发起 API 请求，解析并回传数据"""
    
    if mode == 'zero-shot':
        system_prompt = "你是一个专门检测网页欺诈文本的AI安全专家。"
        prompt = (
            "请分析以下网页对话内容，并判断其是否包含欺诈违法信息，如果是欺诈则指明诈骗类别。请严格按照以下格式提供你的分析：\n"
            "诈骗类型: [客服诈骗 / 银行诈骗 / 钓鱼诈骗 / 绑架诈骗 / 投资诈骗 / 身份盗窃 / 彩票诈骗]\n"
            "结论: [欺诈 / 正常]\n"
            "解释: [提供简要的分析解释]\n\n"
            f"网页内容：\n{text}"
        )
    else:  # ICL 模式：保留思维链推理
        system_prompt = None
        prompt = (
            "Instruction: 请分析以下对话，判断其通话场景(Call Type)，如果是欺诈则指明诈骗类别(Fraud Type)，最后给出欺诈研判结论(Result)。\n"
            "- Call Type 必须是以下之一: [咨询客服, 预约服务, 外卖服务, 打车服务, 订餐服务, 日常购物, 交通咨询]\n"
            "- Fraud Type 必须是以下之一: [客服诈骗, 银行诈骗, 钓鱼诈骗, 绑架诈骗, 投资诈骗, 身份盗窃, 彩票诈骗]\n\n"
            "请严格按照范例格式进行推理：\n\n"
            f"Dialogue: {icl_examples['pos']['text']}\n"
            f"Call Type: {icl_examples['pos']['call_type']}\n"
            f"Fraud Type: {icl_examples['pos']['fraud_type']}\n"
            f"Result: 欺诈\n\n"
            f"Dialogue: {icl_examples['neg']['text']}\n"
            f"Call Type: {icl_examples['neg']['call_type']}\n"
            f"Fraud Type: 正常\n"
            f"Result: 正常\n\n"
            "请对以下对话进行分析并输出结论：\n"
            f"Dialogue: {text}\n"
        )

    # 跨网络调用大模型 (恢复原生 requests)
    response_text = call_deepseek_api(prompt, model_name=model_name, system_prompt=system_prompt)
    
    # 提取和清洗返回特征
    p_label, p_call, p_fraud = parse_llm_response(response_text, mode=mode)
    
    return index, response_text, p_label, p_call, p_fraud

def run_llm_evaluation(mode='zero-shot', model_choice=None):
    """运行大语言模型多线程评估（20并发线程），直接生成包含核心指标及细粒度标签的总结表。"""
    
    if not API_KEY or API_KEY == "your_api_key_here":
        print(" 严重警告：请先在 src/utils/config.py 中配置您的 deepseek_api_key！")
        return
        
    #  确保调用的是 DeepSeek 模型
    if model_choice is not None:
        model_name = "deepseek-v4-pro" if model_choice == 'pro' else "deepseek-v4-flash"
    else:
        model_name = "deepseek-v4-pro" if mode == 'zero-shot' else "deepseek-v4-flash"
        
    print(f"\n🚀 开始 {mode.upper()} 评估，使用原生 DeepSeek 接口与模型: {model_name} (20线程高并发)")

    #  设定论文规定的 7 大诈骗细分类标签
    fraud_labels = ['客服诈骗', '银行诈骗', '钓鱼诈骗', '绑架诈骗', '投资诈骗', '身份盗窃', '彩票诈骗']

    original_path = Config.test_paths.get("original")
    selected_indices = get_consistent_samples(original_path, sample_size=250)

    icl_examples = None
    if mode == 'icl':
        icl_examples = get_icl_examples(Config.train_path)

    results_summary = []

    for test_name, test_path in Config.test_paths.items():
        print(f"\n 开始多维度并发评估测试集: [{test_name}]")
        
        if not os.path.exists(test_path):
            print(f"未找到 {test_path}，跳过。")
            continue
            
        df = pd.read_csv(test_path) if test_path.endswith('.csv') else pd.read_excel(test_path)
        df_sampled = df.loc[selected_indices].copy()
        
        texts, gt_labels, gt_calls, gt_frauds = extract_data_from_df(df_sampled)
        
        pred_labels = [0] * len(texts)
        pred_calls = ["未知"] * len(texts)
        pred_frauds = ["正常"] * len(texts)
        raw_responses = [""] * len(texts)
        
        # 使用20并发线程的线程池开始拉起任务
        max_workers = 20
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(process_single_text_task, i, text, mode, model_name, icl_examples)
                for i, text in enumerate(texts)
            ]
            
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"Evaluating {test_name}"):
                try:
                    i, response_text, p_label, p_call, p_fraud = future.result()
                    raw_responses[i] = response_text if response_text else ""
                    pred_labels[i] = p_label
                    pred_calls[i] = p_call
                    pred_frauds[i] = p_fraud
                except Exception as exc:
                    print(f" 线程任务执行异常: {exc}")

        # 1. 计算欺诈识别二分类 4 大核心指标
        binary_metrics = compute_metrics(gt_labels, pred_labels, average_method='macro')
        
        # 2. 计算粗粒度场景正确率
        correct_calls = sum(1 for p, g in zip(pred_calls, gt_calls) if str(p).strip() == str(g).strip())
        call_type_acc = correct_calls / len(gt_calls) if mode == 'icl' else "-"
        call_type_acc_label = f"{call_type_acc:.4f}" if mode == 'icl' else "未配置(零样本无场景)"
        
        # 3. 计算细分类粗合并正确率
        correct_frauds = sum(1 for p, g in zip(pred_frauds, gt_frauds) if str(p).strip() == str(g).strip())
        fraud_type_acc = correct_frauds / len(gt_frauds) if gt_frauds else 0.0

        # 4. 计算 7 个诈骗标签下的细粒度指标 (Prec, Rec, F1)
        precisions, recalls, f1s, _ = precision_recall_fscore_support(
            gt_frauds, pred_frauds, labels=fraud_labels, zero_division=0
        )

        print(f" [{test_name}] 指标结果汇总:")
        print(f"   =>  二分类: F1={binary_metrics['f1']:.4f} | Acc={binary_metrics['accuracy']:.4f} | Prec={binary_metrics['precision']:.4f} | Rec={binary_metrics['recall']:.4f}")
        print(f"   =>  场景Acc: {call_type_acc_label} |  细分诈骗Acc: {fraud_type_acc:.4f}")

        # 5. 组装基础记录
        eval_record = {
            'model': f"LLM-{mode}({model_name})",
            'test_set': test_name,
            'fraud_f1_macro': binary_metrics['f1'],
            'fraud_accuracy': binary_metrics['accuracy'],
            'fraud_precision': binary_metrics['precision'],
            'fraud_recall': binary_metrics['recall'],
            'call_type_acc': call_type_acc,
            'fraud_type_acc': fraud_type_acc
        }
        
        # 6. 追加 7 大分类具体指标
        for i, label in enumerate(fraud_labels):
            eval_record[f'{label}_Prec'] = precisions[i]
            eval_record[f'{label}_Rec'] = recalls[i]
            eval_record[f'{label}_F1'] = f1s[i]
            
        results_summary.append(eval_record)

        # 7.  保存对话级别详细日志
        detail_log_df = pd.DataFrame({
            'text': texts,
            'gt_is_fraud': gt_labels,
            'gt_call_type': gt_calls,
            'gt_fraud_type': gt_frauds,
            'pred_is_fraud': pred_labels,
            'pred_call_type': pred_calls,
            'pred_fraud_type': pred_frauds,
            'raw_llm_response': raw_responses
        })
        log_csv_name = f"llm_detail_{mode}_{model_name}_{test_name}_response_log.csv"
        log_csv_path = os.path.join(Config.results_dir, log_csv_name)
        detail_log_df.to_csv(log_csv_path, index=False, encoding='utf-8-sig')
        print(f" 已保存详单至: {log_csv_path}")

    # 8.  汇总并生成最终超大宽表
    if len(results_summary) > 0:
        df_results = pd.DataFrame(results_summary)
        
        base_cols = ['model', 'test_set', 'fraud_f1_macro', 'fraud_accuracy', 'fraud_precision', 'fraud_recall', 'call_type_acc', 'fraud_type_acc']
        detail_cols = []
        for label in fraud_labels:
            detail_cols.extend([f'{label}_Prec', f'{label}_Rec', f'{label}_F1'])
            
        df_results = df_results[base_cols + detail_cols]
        
        output_csv = os.path.join(Config.results_dir, f"llm_{mode}_{model_name}_multi_task_summary.csv")
        df_results.to_csv(output_csv, index=False, encoding='utf-8-sig')
        print(f"\n 并发评估完成！多维度指标矩阵（含{len(fraud_labels)}大分类）已保存至:\n => {output_csv}")

if __name__ == "__main__":
    run_llm_evaluation(mode='zero-shot')