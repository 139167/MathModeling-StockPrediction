import pandas as pd
import numpy as np

df = pd.read_csv('./SPSS Calc Sentiment.csv')
print(df)

corr_matrix = df[['MSt1', 'MSt2', 'MSt3', 'Price']].corr()

print(corr_matrix)

contribution = corr_matrix['Price'].drop('Price') ** 2

print(contribution)

contribution_percentage = contribution / contribution.sum() * 100

print(contribution_percentage)
