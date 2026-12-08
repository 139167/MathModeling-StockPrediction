import pandas as pd
from datetime import datetime

data1 = pd.read_csv('data/processed/sentiment_daily_index.csv')
data2 = pd.read_csv('data/processed/000016-Data-Processed.csv')

def convert_dates_to_day_numbers(dates):
    base_date = datetime.strptime(dates[0], '%Y-%m-%d')
    day_numbers = [1]  # The first date is always day 1

    for date in dates[1:]:
        current_date = datetime.strptime(date, '%Y-%m-%d')
        day_number = (current_date - base_date).days + 1
        day_numbers.append(day_number)

    return day_numbers

# data1['date'] = convert_dates_to_day_numbers(data1['date'])

# Remove element not existing in both lists
data1 = data1[data1['date'].isin(data2['Date'])]
data2 = data2[data2['Date'].isin(data1['date'])]
print(data1)
print(data2)

# Write to csv
data1.to_csv('data/processed/sentiment_daily_index_aligned.csv', index=False)
data2.to_csv('data/processed/000016-Out.csv', index=False)