from snownlp import SnowNLP
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from tqdm import tqdm

data = pd.read_csv('data/interim/Comment-Fixed.csv')
# print(data)

def convert_dates_to_day_numbers(dates):
    base_date = datetime.strptime(dates[0], '%Y-%m-%d')
    day_numbers = [1]  # The first date is always day 1

    for date in dates[1:]:
        current_date = datetime.strptime(date, '%Y-%m-%d')
        day_number = (current_date - base_date).days + 1
        day_numbers.append(day_number)

    return day_numbers

post_title = data['post_title']
date = data['post_date']
dates = convert_dates_to_day_numbers(date)
post_view = data['post_view']
comment_num = data['comment_num']

sentiments = []

# Calculate average sentiment points for each date
# The fuck is this fucking function?
for date in tqdm(dates):
    sentiment_points = 0
    count = 0

    for i in range(len(data)):
        if dates[i] == date:
            comment = post_title[i]
            s = SnowNLP(comment)
            sentiment_points += s.sentiments
            count += 1

    if count != 0:
        sentiments.append(sentiment_points / count)
    else:
        sentiments.append(0)

print("Sentiments calculation done")