import pandas as pd

Stock = pd.read_csv('data/processed/000016-Data-Processed.csv')
Comment = pd.read_csv('data/interim/sentiments/Sentiment-Okay.csv')

# 依照 comment 中的日期
# 当 stock 中的日期不存在于 comment 中时，删除该行

Comment = Comment[Comment['date'].isin(Stock['Date'])]
Stock = Stock[Stock['Date'].isin(Comment['date'])]
# print(Stock)
# print(Comment)
Stock.to_csv('data/processed/Stock-info.csv', index=False)
Comment.to_csv('data/processed/Comment-info.csv', index=False)