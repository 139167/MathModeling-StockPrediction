# ---------------------------
# |Date|MSt1|MSt2|MSt3|Price|
# ---------------------------
# |    |    |    |    |     |
# ---------------------------
# |    |    |    |    |     |
# ---------------------------
# Form

import pandas as pd

# 读取 CSV 文件
df = pd.read_csv('./情感分析-按行-SPSS.csv')


# 计算每一天的平均分数
average_scores = df.groupby('Date')['Score'].mean().reset_index()

# 重命名列
average_scores.columns = ['Date', 'Score']

# 生成 MSt1、MSt2 和 MSt3 列
average_scores['MSt1'] = average_scores['Score'].shift(2)
average_scores['MSt2'] = average_scores['Score'].shift(1)
average_scores['MSt3'] = average_scores['Score']

# 删除多余的行
average_scores = average_scores.dropna()

# 打印结果
print(average_scores)
average_scores.to_csv('./SPSS Calc Sentiment.csv', index=False)