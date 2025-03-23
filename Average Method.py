import pandas as pd

df = pd.read_csv('./Out.csv', usecols=['Date', 'idx'])

daily_mean = df.groupby('Date')['idx'].mean().round(8).reset_index()

daily_mean = daily_mean.sort_values('Date', ascending=True)

print("日均 idx 计算结果：")
print(daily_mean.to_string(index=False))

daily_mean.to_csv('Average-Method-Result.csv', index=False)