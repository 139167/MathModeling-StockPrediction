import pandas as pd
from datetime import datetime, timedelta

df = pd.read_csv('./Model/Daili.csv')

def calculate_date(day_number):
    base_date = datetime(2018, 1, 2)
    date = base_date + timedelta(days=day_number - 1)
    return date.strftime('%Y-%m-%d')
"""
# change YYYY-MM-DD to day number
import pandas as pd

# 将日期转换为 datetime 格式
df['Date'] = pd.to_datetime(df['Date'])

# 设置基准日期
base_date = pd.to_datetime('2017-12-31')

# 计算天数
df['Date'] = (df['Date'] - base_date).dt.days

# 打印结果
print(df)
"""

df['Date'] = df['Date'].apply(calculate_date)
print(df)

df.to_csv('./Model/Daili.csv', index=False)