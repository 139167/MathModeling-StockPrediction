import pandas as pd
import numpy as np

# 读取数据
df = pd.read_csv('data/raw/上证50Comment.csv')

# 数据预处理：根据总得分分类为正面、负面和中性
df['情绪分类'] = np.where(df['总得分'] > 0, 1, np.where(df['总得分'] < 0, -1, 0))

# 获取唯一的日期
dates = df['发布日期'].unique()

# 初始化结果数组
result = []

# 计算每个日期的正面、负面和中性情绪数量
for date in dates:
    mask = df['发布日期'] == date
    pos = (df['情绪分类'][mask] == 1).sum()
    neg = (df['情绪分类'][mask] == -1).sum()
    # idx = np.log((1 + pos) / (1 + neg))
    # idx = np.divide(pos - neg, pos + neg, out=np.zeros_like(pos - neg, dtype=float), where=pos + neg!=0)
    idx = np.divide(np.log(1 + pos), 1 + neg)
    result.append([date, idx])

# 保存结果
out = pd.DataFrame(result, columns=['date', 'idx'])
out.to_csv('data/processed/sentiment_daily_index_cnki.csv', index=False)
