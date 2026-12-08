import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import cohen_kappa_score
import os
from tqdm import tqdm
import warnings

# 设置中文字体和忽略警告
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # Mac
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings("ignore", category=RuntimeWarning)

def create_score_bins(score):
    """将分数分配到10个档位（左闭右开，最后一个闭区间）"""
    if pd.isna(score) or not isinstance(score, (int, float)):
        return np.nan
    
    bins = [
        (0.8, 1.0, False),   # 1档：0.8 <= x < 1.0
        (0.6, 0.8, False),    # 2档
        (0.4, 0.6, False),    # 3档
        (0.2, 0.4, False),    # 4档
        (0.0, 0.2, False),    # 5档
        (-0.2, 0.0, False),   # 6档
        (-0.4, -0.2, False),  # 7档
        (-0.6, -0.4, False),  # 8档
        (-0.8, -0.6, False),  # 9档
        (-1.0, -0.8, True)    # 10档：-1.0 <= x <= -0.8
    ]
    
    for i, (lower, upper, include_right) in enumerate(bins, 1):
        if (lower <= score < upper) or (include_right and lower <= score <= upper):
            return i
    return np.nan  # 超出范围的值

def load_and_process_run_files(run_files):
    """加载并处理所有运行文件"""
    all_dfs = []
    for file in tqdm(run_files, desc="加载文件"):
        try:
            df = pd.read_csv(file)
            # 清理数据
            df['Score'] = pd.to_numeric(df['Score'], errors='coerce')
            df = df.dropna(subset=['Score'])
            # 确保分数在[-1,1]范围内
            df['Score'] = df['Score'].clip(-1.0, 1.0)
            # 分配档位
            df['Score_Bin'] = df['Score'].apply(create_score_bins)
            df = df.dropna(subset=['Score_Bin'])
            # 从文件名提取Run_ID
            run_id = int(os.path.splitext(file)[0].split('_')[-1])
            df['Run_ID'] = run_id
            all_dfs.append(df)
        except Exception as e:
            print(f"处理文件 {file} 出错: {str(e)}")
    
    if not all_dfs:
        raise ValueError("没有有效数据可处理")
    return pd.concat(all_dfs, ignore_index=True)

def calculate_cohens_kappa(combined_df):
    """计算Cohen's Kappa（带完整错误处理）"""
    run_ids = sorted(combined_df['Run_ID'].unique())
    if len(run_ids) < 2:
        print("需要至少2次运行结果")
        return {}
    
    kappa_results = {}
    for i in tqdm(range(len(run_ids)), desc="计算Kappa"):
        for j in range(i+1, len(run_ids)):
            run1 = run_ids[i]
            run2 = run_ids[j]
            
            # 获取两个运行的共同评论
            df1 = combined_df[combined_df['Run_ID'] == run1]
            df2 = combined_df[combined_df['Run_ID'] == run2]
            merged = pd.merge(df1, df2, on='Comment_ID', suffixes=('_1', '_2'))
            
            if len(merged) < 3:  # 至少需要3个样本
                print(f"Run{run1}和Run{run2}的共同评论不足({len(merged)}个)")
                kappa_results[f"Run{run1}_vs_Run{run2}"] = None
                continue
                
            try:
                # 确保类型正确并过滤NaN
                rater1 = merged['Score_Bin_1'].astype(int)
                rater2 = merged['Score_Bin_2'].astype(int)
                kappa = cohen_kappa_score(rater1, rater2)
                kappa_results[f"Run{run1}_vs_Run{run2}"] = round(kappa, 3)
            except Exception as e:
                print(f"计算Run{run1}和Run{run2}的Kappa出错: {str(e)}")
                kappa_results[f"Run{run1}_vs_Run{run2}"] = None
    
    return kappa_results
def plot_results(combined_df, kappa_results):
    """绘制所有可视化图表"""
    os.makedirs("results", exist_ok=True)
    
    # 1. 评分分布图（保持不变）
    plt.figure(figsize=(12, 6))
    for run_id, group in combined_df.groupby('Run_ID'):
        sns.kdeplot(group['Score'], label=f'Run {run_id}', linewidth=2)
    for x in np.arange(-1, 1.01, 0.2):
        plt.axvline(x=x, color='gray', linestyle=':', alpha=0.5)
    plt.title('情绪评分分布（按档位划分）')
    plt.xlabel('情绪评分')
    plt.ylabel('密度')
    plt.legend()
    plt.savefig('results/figures/score_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 档位分布图（修复部分）
    plt.figure(figsize=(12, 6))
    
    # 获取实际存在的档位
    bin_counts = combined_df['Score_Bin'].value_counts(normalize=True).sort_index()
    existing_bins = bin_counts.index.tolist()
    
    # 创建对应的标签（只包含实际存在的档位）
    bin_labels = [
        f"{int(bin)}档" 
        for bin in existing_bins
    ]
    
    # 确保颜色一致
    palette = {
        1: '#1f77b4', 2: '#ff7f0e', 3: '#2ca02c', 4: '#d62728', 
        5: '#9467bd', 6: '#8c564b', 7: '#e377c2', 8: '#7f7f7f', 
        9: '#bcbd22', 10: '#17becf'
    }
    colors = [palette[bin] for bin in existing_bins]
    
    sns.barplot(x=bin_labels, 
                y=bin_counts*100, 
                palette=colors)
    
    plt.title('情绪评分档位分布')
    plt.xlabel('档位')
    plt.ylabel('百分比(%)')
    plt.xticks(rotation=45)
    plt.savefig('results/figures/bin_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Kappa热力图（保持不变）
    if kappa_results:
        n_runs = max(int(k.split('_vs_Run')[-1]) for k in kappa_results.keys())
        kappa_matrix = np.eye(n_runs)
        
        for key, kappa in kappa_results.items():
            if kappa is None:
                continue
            i, j = map(int, [key.split('_vs_Run')[0][3:], key.split('_vs_Run')[1]])
            kappa_matrix[i-1][j-1] = kappa
            kappa_matrix[j-1][i-1] = kappa
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(kappa_matrix, annot=True, fmt=".2f", cmap="YlGnBu",
                   xticklabels=[f'Run {i+1}' for i in range(n_runs)],
                   yticklabels=[f'Run {i+1}' for i in range(n_runs)],
                   vmin=0, vmax=1)
        plt.title('Cohen\'s Kappa 一致性')
        plt.savefig('results/figures/kappa_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    # 1. 获取数据文件
    run_dir = 'data/interim/llm_runs'
    run_files = sorted([os.path.join(run_dir, f) for f in os.listdir(run_dir) if f.startswith('Run_') and f.endswith('.csv')])
    if not run_files:
        print("未找到 Run_*.csv 文件！请确认 data/interim/llm_runs/ 下存在运行结果")
        exit()
    
    print("找到运行文件:", *run_files, sep="\n- ")
    
    # 2. 加载和处理数据
    try:
        combined_df = load_and_process_run_files(run_files)
        print(f"\n有效数据统计:")
        print(f"- 总评论数: {len(combined_df)}")
        print(f"- 平均每个运行评论数: {len(combined_df)/len(run_files):.1f}")
        print(f"- 档位分布:\n{combined_df['Score_Bin'].value_counts().sort_index()}")
    except Exception as e:
        print(f"\n数据加载失败: {str(e)}")
        exit()
    
    # 3. 计算一致性
    kappa_results = calculate_cohens_kappa(combined_df)
    
    # 4. 可视化
    print("\n生成可视化图表...")
    plot_results(combined_df, kappa_results)
    
    # 5. 保存结果
    combined_df.to_csv('results/tables/combined_results.csv', index=False)
    with open('results/tables/kappa_results.txt', 'w') as f:
        f.write("Cohen's Kappa:\n")
        for k, v in kappa_results.items():
            f.write(f"{k}: {v if v is not None else '计算失败'}\n")
    
    print("\n✅ 处理完成！")
    print("- 表格: results/tables/combined_results.csv")
    print("- 表格: results/tables/kappa_results.txt")
    print("- 图:   results/figures/score_distribution.png")
    print("- 图:   results/figures/bin_distribution.png")
    print("- 图:   results/figures/kappa_heatmap.png")