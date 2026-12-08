import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from ollama import Client
from sklearn.metrics import cohen_kappa_score
import os
from tqdm import tqdm
import time


class StockSentimentAnalyzer:
    def __init__(self, model_name="qwen:32b"):
        self.client = Client(host='http://10.147.20.93:11434/', timeout=60)
        self.model = model_name
        self.prompt_template = """请分析以下中文股票市场评论的情绪强度..."""  # 保持原有提示模板

    def analyze_sentiment(self, text, max_retries=3):
        # 保持原有情感分析方法
        pass

def safe_read_csv(file_path):
    """安全读取CSV文件，处理可能的编码问题"""
    try:
        return pd.read_csv(file_path)
    except UnicodeDecodeError:
        return pd.read_csv(file_path, encoding='gbk')  # 尝试GBK编码
    except Exception as e:
        print(f"无法读取文件 {file_path}: {str(e)}")
        return None

def process_comments(input_file, output_file, max_comments=100):
    """处理评论并保存结果，支持断点续传"""
    # 检查已有结果
    existing_results = []
    if os.path.exists(output_file):
        existing_df = safe_read_csv(output_file)
        if existing_df is not None and not existing_df.empty:
            existing_results = existing_df.to_dict('records')
            processed_ids = [r['Comment_ID'] for r in existing_results]
            print(f"检测到已有 {len(existing_results)} 条结果，将继续处理剩余评论")
        else:
            processed_ids = []
    else:
        processed_ids = []
    
    # 读取输入数据
    try:
        df = pd.read_csv(input_file)
        info = df.head(max_comments).values.tolist()
    except Exception as e:
        print(f"读取输入文件失败: {str(e)}")
        return existing_results
    
    # 初始化分析器
    analyzer = StockSentimentAnalyzer()
    results = existing_results.copy()
    
    # 处理新评论
    for idx, infos in enumerate(tqdm(info, desc="处理进度"), 1):
        if idx in processed_ids:
            continue
            
        try:
            date = infos[0]
            comment = infos[1]
            score = analyzer.analyze_sentiment(comment)
            
            results.append({
                'Comment_ID': idx,
                'Date': date,
                'Comment': comment,
                'Score': score,
                'Run_ID': os.path.splitext(os.path.basename(output_file))[0]
            })
            
            # 实时保存进度
            pd.DataFrame(results).to_csv(output_file, index=False, encoding='utf-8-sig')
        except Exception as e:
            print(f"处理第 {idx} 条评论时出错: {str(e)}")
            continue
    
    return results
def calculate_cohens_kappa(run_files):
    """计算Cohen's Kappa，自动处理NaN值"""
    all_scores = []
    for file in run_files:
        df = safe_read_csv(file)
        if df is None:
            continue
            
        # 过滤无效值并确保数据类型正确
        scores = pd.to_numeric(df['Score'], errors='coerce')
        scores = scores[~np.isnan(scores)].tolist()  # 移除NaN值
        if len(scores) > 0:
            all_scores.append(scores)
    
    if len(all_scores) < 2:
        print("至少需要2组有效数据才能计算Kappa")
        return {}
    
    # 确保所有运行结果长度一致
    min_length = min(len(s) for s in all_scores)
    kappa_results = {}
    
    for i in range(len(all_scores)):
        for j in range(i+1, len(all_scores)):
            # 离散化评分
            try:
                rater1 = pd.cut(all_scores[i][:min_length], 
                               bins=[-1, -0.6, -0.2, 0.2, 0.6, 1], 
                               labels=[0, 1, 2, 3, 4])
                rater2 = pd.cut(all_scores[j][:min_length], 
                               bins=[-1, -0.6, -0.2, 0.2, 0.6, 1], 
                               labels=[0, 1, 2, 3, 4])
                
                # 转换为numpy数组并移除NaN
                rater1 = rater1[~pd.isna(rater1)].astype(int)
                rater2 = rater2[~pd.isna(rater2)].astype(int)
                
                # 确保长度一致
                min_len = min(len(rater1), len(rater2))
                if min_len == 0:
                    print(f"Run {i+1} 和 Run {j+1} 无有效数据可比较")
                    continue
                    
                kappa = cohen_kappa_score(rater1[:min_len], rater2[:min_len])
                kappa_results[f"Run_{i+1}_vs_Run_{j+1}"] = round(kappa, 3)
            except Exception as e:
                print(f"计算Run {i+1}和Run {j+1}的Kappa时出错: {str(e)}")
                continue
    
    return kappa_results

def visualize_results(run_files, kappa_results):
    """可视化结果，自动处理异常"""
    try:
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # Mac系统常用中文字体
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    except:
        try:
            plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统常用中文字体
            plt.rcParams['axes.unicode_minus'] = False
        except:
            print("警告: 无法设置中文字体，图表可能显示乱码")
    
    try:
        # 使用兼容的样式名称
        plt.style.use('seaborn-v0_8') if 'seaborn-v0_8' in plt.style.available else plt.style.use('ggplot')
    except:
        plt.style.use('default')  # 保底使用默认样式
    
    os.makedirs("plots", exist_ok=True)
    
    # 1. 评分分布图
    plt.figure(figsize=(12, 6))
    for i, file in enumerate(run_files, 1):
        df = safe_read_csv(file)
        if df is not None and 'Score' in df.columns:
            scores = pd.to_numeric(df['Score'], errors='coerce').dropna()
            if len(scores) > 0:
                sns.kdeplot(scores, label=f'Run {i}', linewidth=2)
    
    plt.title('Sentiment Score Distribution Comparison')
    plt.xlabel('Sentiments')
    plt.ylabel('Density')
    plt.legend()
    plt.savefig('results/figures/score_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Kappa热力图
    if kappa_results:
        try:
            n_runs = len(run_files)
            kappa_matrix = np.eye(n_runs)
            
            for key, kappa in kappa_results.items():
                i, j = map(int, re.findall(r'\d+', key))
                kappa_matrix[i-1][j-1] = kappa
                kappa_matrix[j-1][i-1] = kappa
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(kappa_matrix, annot=True, fmt=".2f", cmap="YlGnBu",
                        xticklabels=[f'Run {i+1}' for i in range(n_runs)],
                        yticklabels=[f'Run {i+1}' for i in range(n_runs)],
                        vmin=0, vmax=1)
            plt.title('Cohen\'s Kappa')
            plt.savefig('results/figures/kappa_heatmap.png', dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"生成热力图时出错: {str(e)}")

if __name__ == "__main__":
    # 配置参数
    input_csv = 'data/interim/Comment-同长度.csv'
    output_prefix = 'Run'
    num_runs = 5
    max_comments = 100
    
    # 运行处理
    run_files = []
    for i in range(1, num_runs+1):
        output_csv = f"data/interim/llm_runs/{output_prefix}_{i}.csv"
        print(f"\n▶ 开始处理第 {i}/{num_runs} 次运行...")
        
        # 如果文件已存在且完整，跳过处理
        if os.path.exists(output_csv):
            df = safe_read_csv(output_csv)
            if df is not None and len(df) >= max_comments:
                print(f"检测到完整结果文件 {output_csv}，跳过处理")
                run_files.append(output_csv)
                continue
        
        process_comments(input_csv, output_csv, max_comments)
        run_files.append(output_csv)
    
    # 计算一致性
    print("\n🔍 计算评分一致性...")
    kappa_scores = calculate_cohens_kappa(run_files)
    for comp, kappa in kappa_scores.items():
        print(f"{comp}: {kappa}")
    
    # 可视化
    print("\n📊 生成可视化图表...")
    visualize_results(run_files, kappa_scores)
    
    print("\n✅ 处理完成！结果已保存到：")
    print(f"- 运行结果: {run_files}")
    print(f"- 图表文件: results/figures/ 目录")
