# 已废弃（一次性修补脚本，仅存档）
# 作用：给知网情感分析结果补一列“发布时间”，使日期与评论一一对应。
# 源文件与输出文件均已被更规范的流程取代，路径按 2026-12 整理后的目录更新。
import pandas as pd

data1 = pd.read_csv('data/processed/comments_scored_cnki.csv')
data2 = pd.read_csv('data/interim/纯评论.csv')

data_add = data2['post_date']
data1['发布时间'] = data_add

print(data1)
data1.to_csv('data/processed/comments_scored_cnki.csv', index=False)
