import sys
import argparse
from src.train import train
from src.evaluate import evaluate
from src.models.llm_evaluator import run_llm_evaluation

def main():
    parser = argparse.ArgumentParser(description="欺诈检测模型 - 训练与评估控制中心")
    
    # 增加 llm_eval 命令
    parser.add_argument('command', choices=['train', 'eval', 'llm_eval'], 
                        help="执行的指令: train (训练模型), eval (评估本地模型), llm_eval (大模型API评估)")
    
    # 通用参数
    parser.add_argument('--model', type=str, default='bert', choices=['transformer', 'bert', 'chinesebert'], 
                        help="本地模型架构 (默认: bert)")
    parser.add_argument('--epochs', type=int, default=10, 
                        help="设置训练的轮数 (仅 train 生效)")
                        
    # LLM 专属参数
    parser.add_argument('--llm_mode', type=str, default='zero-shot', choices=['zero-shot', 'icl'], 
                        help="大模型评估模式：zero-shot 或 icl")
    parser.add_argument('--llm_model', type=str, default=None, choices=['pro', 'flash'], 
                        help="选择大模型具体版本：pro (deepseek-v4-pro) 或 flash (deepseek-v4-flash)。如果不指定，系统会使用原论文预设（零样本用pro，ICL用flash）")

    # 解析当前命令
    args, unknown = parser.parse_known_args()

    # 清空 sys.argv，防止后续引入脚本内的 parser 报错
    sys.argv = [sys.argv[0]]

    # 按照指令执行分离的操作
    if args.command == 'train':
        print(f" [启动训练任务] -> 目标模型: {args.model} | 训练轮数: {args.epochs}")
        train(model_type=args.model, epochs=args.epochs)
        
    elif args.command == 'eval':
        print(f" [启动本地模型评估] -> 目标模型: {args.model}")
        evaluate(model_type=args.model)
        
    elif args.command == 'llm_eval':
        # 打印启动日志
        target_model_label = args.llm_model if args.llm_model else ("pro (默认)" if args.llm_mode == 'zero-shot' else "flash (默认)")
        print(f" [启动大模型实验评估] -> 模式: {args.llm_mode.upper()} | 使用版本: {target_model_label.upper()}")
        run_llm_evaluation(mode=args.llm_mode, model_choice=args.llm_model)

if __name__ == '__main__':
    main()