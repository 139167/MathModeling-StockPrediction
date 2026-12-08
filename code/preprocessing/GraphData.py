import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime

# Function to convert a list of dates to day numbers
def convert_dates_to_day_numbers(dates):
    base_date = datetime.strptime(dates[0], '%Y-%m-%d')
    day_numbers = [1]  # The first date is always day 1

    for date in dates[1:]:
        current_date = datetime.strptime(date, '%Y-%m-%d')
        day_number = (current_date - base_date).days + 1
        day_numbers.append(day_number)

    return day_numbers

# Read the data from the csv file
data = pd.read_csv('data/raw/000016-Data.csv')

# Get the columns - 交易日期_TrdDt - 收盘价_ClPr - 涨跌幅_ChgPct
date = data['交易日期_TrdDt']
close_price = data['收盘价_ClPr']
change_percent = data['涨跌幅_ChgPct']
idxdret = data['指数日收益率_IdxDRet']

# dates = convert_dates_to_day_numbers(date)
# print(dates)

# Return the dates, close price and change percent into a new csv file
data = {'Date': date, 'Close Price': close_price, 'Change Percent': change_percent, 'IdxDRet': idxdret}
df = pd.DataFrame(data)
df.to_csv('data/processed/000016-Data-Processed.csv', index=False)
