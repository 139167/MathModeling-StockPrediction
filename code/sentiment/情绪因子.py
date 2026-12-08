import pandas as pd
import numpy as np
from transformers import pipeline
import jieba
import torch
import warnings
from snownlp import SnowNLP
import string

warnings.filterwarnings("ignore")

with open('data/interim/StopWords.txt', 'r', encoding='utf-8') as f:
    Stopwords = f.read().splitlines()

# Update Blacklist to include all numbers and special characters
Blacklist = ['，', '丶', '“', '”', '、', '《', '》'] + list(string.digits) + list(string.punctuation)  # Adds '0-9' and common punctuation to the blacklist
Blacklist += Stopwords


def method2(df, Blacklist):
    print("Device = Cuda? ", torch.cuda.is_available())
    sentiment_analyzer = pipeline("sentiment-analysis", device="cuda" if torch.cuda.is_available() else "cpu")
    print("Sentiment analysis model loaded successfully.")

    def remove_unwanted(text):
        for word in Blacklist:
            # Remove the word from the text
            text = text.replace(word, '')
        return text

    def tokenize(text):
        return list(jieba.cut(text))

    # Apply remove_unwanted function to clean the text
    df['post_title'] = df['post_title'].apply(remove_unwanted)

    # Apply tokenize function and create a new DataFrame with each word and its post_date
    tokenized_data = df.apply(lambda row: [(word, row['post_date']) for word in tokenize(row['post_title'])], axis=1)
    tokenized_df = pd.DataFrame([item for sublist in tokenized_data for item in sublist], columns=['word', 'post_date'])

    # Filter out words in the Blacklist
    tokenized_df = tokenized_df[~tokenized_df['word'].isin(Blacklist)]

    print(tokenized_df)
    print("Tokenize done.")

    # 定义函数来计算正面和负面情感分数
    def calculate_sentiments(text):
        result = sentiment_analyzer(text)
        positive_count = sum(1 for r in result if r['label'] == 'POSITIVE')
        negative_count = sum(1 for r in result if r['label'] == 'NEGATIVE')
        return positive_count, negative_count

    # 计算每个词的正面和负面情感分数
    tokenized_df['positive_sentiment_count'], tokenized_df['negative_sentiment_count'] = zip(*tokenized_df['word'].apply(calculate_sentiments))
    print("Sentiment scores calculated successfully.")

    # 计算一天内的正面和负面情感总数
    daily_sentiment = tokenized_df.groupby('post_date').agg({
        'positive_sentiment_count': 'sum',
        'negative_sentiment_count': 'sum'
    }).reset_index()

    # 定义四种情感分数的计算方法
    def calculate_mst(row):
        positive = row['positive_sentiment_count']
        negative = row['negative_sentiment_count']
        mst2 = np.log((1 + positive) / (1 + negative))

        return pd.Series([mst2], index=['MSt2'])

    # 应用到每日情感数据
    daily_sentiment[['MSt2']] = daily_sentiment.apply(calculate_mst, axis=1)

    # 打印结果
    print(daily_sentiment)
    return daily_sentiment, tokenized_df


def method3(df, Blacklist):
    # Tokenize the text
    print("Dataset Tokenizing")

    # Remove some unwanted information
    def remove_unwanted(text):
        for word in Blacklist:
            # Remove the word from the text
            text = text.replace(word, '')
        return text

    def tokenize(text):
        return list(jieba.cut(text))

    # Apply remove_unwanted function to clean the text
    df['post_title'] = df['post_title'].apply(remove_unwanted)

    # Apply tokenize function and create a new DataFrame with each word and its post_date
    tokenized_data = df.apply(lambda row: [(word, row['post_date']) for word in tokenize(row['post_title'])], axis=1)
    tokenized_df = pd.DataFrame([item for sublist in tokenized_data for item in sublist], columns=['word', 'post_date'])

    # Filter out words in the Blacklist
    tokenized_df = tokenized_df[~tokenized_df['word'].isin(Blacklist)]

    print(tokenized_df)
    print("Tokenize done.")

    # Use snownlp to calculate sentiment scores
    def calculate_sentiment(text):
        s = SnowNLP(text)
        sentiment = s.sentiments
        if sentiment > 0.5:
            return 1  # positive
        elif sentiment < 0.5:
            return 0  # negative

    # Calculate sentiment for each word
    tokenized_df['sentiment'] = tokenized_df['word'].apply(calculate_sentiment)

    # Calculate daily positive sentiment count
    daily_sentiment = tokenized_df.groupby('post_date')['sentiment'].sum().reset_index()

    # Calculate daily negative sentiment count
    daily_sentiment['negative_sentiment_count'] = tokenized_df.groupby('post_date').size().reset_index(name='total_count')['total_count'] - daily_sentiment['sentiment']

    # Calculate sentiment score
    daily_sentiment['sentiment_score'] = np.log((1 + daily_sentiment['sentiment']) / (1 + daily_sentiment['negative_sentiment_count']))

    # Rename columns
    daily_sentiment = daily_sentiment.rename(columns={'sentiment': 'positive_sentiment_count', 'sentiment_score': 'MSt3'})

    # Print results
    print(daily_sentiment)
    return daily_sentiment, tokenized_df



# Example usage
df = pd.read_csv('data/interim/Comment-Fixed.csv')
Stock = pd.read_csv('data/processed/000016-Data-Processed.csv')

# Convert the 'post_date' column to day numbers
def convert_dates_to_day_numbers(dates):
    base_date = dates.min()
    day_numbers = [(date - base_date).days + 1 for date in dates]
    return day_numbers

df['post_date'] = convert_dates_to_day_numbers(pd.to_datetime(df['post_date']))

# Using Method
daily_sentiment, tokenized_df = method2(df, Blacklist)

daily_sentiment.to_csv('data/processed/Method2-Result.csv', index=False)
Stock.to_csv('data/processed/Method2-Stock.csv', index=False)