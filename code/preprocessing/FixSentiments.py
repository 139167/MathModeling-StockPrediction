import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv('data/interim/sentiments/Sentiment-Process.csv')
# print(data)
dates = data['date']

sentiments = data['sentiments']

for date in dates:
    date_new = -(date - 1) + 1
    # print(date)

    # Use the new date value to replace the original
    data['date'] = data['date'].replace(date, date_new)

for sentiment in sentiments:
    sentiment_new = (sentiment - 0.5) * 2
    # print(sentiment)

    # Use the new sentiment value to replace the original
    data['sentiments'] = data['sentiments'].replace(sentiment, sentiment_new)

# print(data)
data.to_csv('data/interim/sentiments/Sentiment-Okay.csv', index=False)

data_000016 = pd.read_csv('data/raw/000016-Data.csv')
data_000016 = data_000016[447:]
dates_000016 = data_000016['交易日期_TrdDt']
change_rate = data_000016['涨跌幅_ChgPct']

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

# Plot dates vs sentiments
ax1.plot(data['date'], data['sentiments'], label='Sentiments')
ax1.set_xlabel('Dates')
ax1.set_ylabel('Sentiment Score')
ax1.set_title('Dates vs Sentiments')
ax1.legend()

# Plot dates_000016 vs change_rate
ax2.plot(dates_000016, change_rate, label='Change Rate', color='orange')
ax2.set_xlabel('Dates')
ax2.set_ylabel('Change Rate')
ax2.set_title('Dates vs Change Rate')
ax2.legend()

# Adjust layout and show plot
plt.tight_layout()
plt.show()