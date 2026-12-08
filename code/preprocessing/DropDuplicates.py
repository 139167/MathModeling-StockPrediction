import pandas as pd

data = pd.read_csv("data/interim/sentiments/Sentiment.csv")
# print(data)

data_cleaned = data.drop_duplicates()
# print(data_cleaned)

data_cleaned.to_csv("data/interim/sentiments/Sentiment-Process.csv", index=False)