import pandas as pd
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import numpy as np

# 设置中文字体和忽略警告
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # Mac
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings("ignore", category=RuntimeWarning)

def calculate_similarity_and_plot():
    # 读取所有必要文件
    try:
        avg_method = pd.read_csv('data/processed/sentiment_daily_index.csv')
        original_data = pd.read_csv('data/raw/000016-Data.csv')
        sentiment_index = pd.read_csv('data/processed/上证50情绪指数.csv')
    except FileNotFoundError as e:
        print(f"文件未找到: {e}")
        return
    except Exception as e:
        print(f"读取文件时出错: {e}")
        return

    # 检查数据是否为空
    if avg_method.empty or original_data.empty or sentiment_index.empty:
        print("其中一个文件为空")
        return

    # 合并数据，基于日期列
    try:
        # 首先合并平均方法和原始数据
        merged = pd.merge(avg_method[['idx', 'Date']], 
                        original_data[['收盘价_ClPr', '涨跌幅_ChgPct', '指数日收益率_IdxDRet', '交易日期_TrdDt']],
                        left_on='Date', right_on='交易日期_TrdDt', how='inner')
        
        # 然后合并情绪指数数据
        sentiment_index['交易日期_TrdDt'] = pd.to_datetime(sentiment_index['交易日期_TrdDt']).dt.strftime('%Y-%m-%d')
        merged['Date'] = pd.to_datetime(merged['Date']).dt.strftime('%Y-%m-%d')
        
        merged = pd.merge(merged, 
                         sentiment_index[['交易日期_TrdDt', '情绪因子1', '情绪因子2', '情绪因子3']],
                         left_on='Date', right_on='交易日期_TrdDt', how='inner')
    except KeyError as e:
        print(f"列名不存在: {e}")
        return
    except Exception as e:
        print(f"合并数据时出错: {e}")
        return

    # 检查合并后数据是否为空
    if merged.empty:
        print("合并后的数据集为空，可能没有匹配的日期")
        return

    # 准备所有要计算相关性的因子
    factors = {
        'LLM因子': 'idx',
        '情绪因子1': '情绪因子1',
        '情绪因子2': '情绪因子2',
        '情绪因子3': '情绪因子3'
    }
    
    targets = {
        '收盘价_ClPr': '收盘价',
        '涨跌幅_ChgPct': '涨跌幅',
        '指数日收益率_IdxDRet': '指数日收益率'
    }

    # 存储所有结果
    all_results = []

    # 计算所有因子与目标的相关性
    for target_col, target_name in targets.items():
        # 删除包含NaN的行
        clean_data = merged[list(factors.values()) + [target_col]].dropna()
        
        if len(clean_data) < 2:
            print(f"数据不足，无法计算{target_col}的相关性")
            continue
            
        for factor_name, factor_col in factors.items():
            corr, p_value = pearsonr(clean_data[factor_col], clean_data[target_col])
            all_results.append({
                '因子': factor_name,
                '目标': target_name,
                '相关系数': corr,
                'p值': p_value,
                '数据点数量': len(clean_data)
            })

    # 将结果转换为DataFrame
    results_df = pd.DataFrame(all_results)

    # 打印结果
    print("相关性分析结果:")
    print(results_df.to_string())

    # 绘制相关系数热力图
    plt.figure(figsize=(12, 8))
    heatmap_data = results_df.pivot(index='因子', columns='目标', values='相关系数')
    sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap='coolwarm', 
                center=0, vmin=-1, vmax=1, linewidths=.5)
    plt.title('因子与股票指标相关系数热力图')
    plt.tight_layout()
    plt.savefig('results/figures/correlation_heatmap.png')
    plt.show()

    # 绘制p值热力图（使用科学计数法显示真实值）
    plt.figure(figsize=(12, 8))
    pvalue_data = results_df.pivot(index='因子', columns='目标', values='p值')
    
    # 对p值取对数以便更好显示显著性
    pvalue_log = -np.log10(pvalue_data)
    
    # 创建自定义颜色映射和标注，使用科学计数法显示p值
    annot = pvalue_data.applymap(lambda x: f"{x:.2e}")  # type: ignore
    sns.heatmap(pvalue_log, annot=annot, fmt="", cmap='YlOrRd_r', 
                linewidths=.5, cbar_kws={'label': '-log10(p值)'})
    plt.title('因子与股票指标p值热力图\n颜色表示显著性(-log10(p值))，标注为原始p值(科学计数法)')
    plt.tight_layout()
    plt.savefig('results/figures/pvalue_heatmap.png')
    plt.show()

    # 绘制各因子与目标的散点图
    for target_col, target_name in targets.items():
        plt.figure(figsize=(15, 10))
        
        for i, (factor_name, factor_col) in enumerate(factors.items(), 1):
            plt.subplot(2, 2, i)
            clean_data = merged[[factor_col, target_col]].dropna()
            
            if len(clean_data) > 1:
                sns.regplot(x=factor_col, y=target_col, data=clean_data, 
                            scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
                corr = clean_data.corr().iloc[0, 1]
                plt.title(f'{factor_name} vs {target_name}\nCorr: {corr:.2f}')
                plt.xlabel(factor_name)
                plt.ylabel(target_name)
        
        plt.tight_layout()
        plt.savefig(f'results/figures/scatter_plots_{target_name}.png')
        plt.show()

if __name__ == "__main__":
    calculate_similarity_and_plot()