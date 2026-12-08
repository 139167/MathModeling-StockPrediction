import pandas as pd

data = pd.read_csv("./Sentiment.csv")
# print(data)

data_cleaned = data.drop_duplicates()
# print(data_cleaned)

data_cleaned.to_csv("./Sentiment-Process.csv", index=False)