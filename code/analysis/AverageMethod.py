import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('data/processed/sentiment_scores.csv', usecols=['Date', 'idx'])
daily_mean = df.groupby('Date')['idx'].mean().round(8).reset_index()
daily_mean = daily_mean.sort_values('Date', ascending=True)

# print("日均 idx 计算结果：")
# print(daily_mean.to_string(index=False))

# daily_mean.to_csv('data/processed/sentiment_daily_index.csv', index=False)

idx = daily_mean["idx"]
X_axis = [i for i in range(len(idx))]

print(type(X_axis))
print(type(idx))

idx = idx.values.tolist()

print(type(idx))

plt.figure(figsize=(8, 6))
plt.plot(X_axis, idx)
plt.xlabel("Date")
plt.ylabel("Idx")
plt.title("Calculated Idx vs Date")
plt.show()