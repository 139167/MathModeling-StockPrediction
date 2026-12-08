# I want to merge M2-Res and M2-Stk together, with the same label of Date
import pandas as pd

data1 = pd.read_csv('data/processed/M2-Res.csv')
data2 = pd.read_csv('data/processed/M2-Stk.csv')

data = pd.merge(data1, data2, on='Date', how='inner')

data.to_csv('data/processed/M2.csv', index=False)