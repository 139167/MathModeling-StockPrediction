import pandas as pd

data = pd.read_csv('data/interim/Comment-Fixed.csv')

data = data[['post_date', 'post_title']]

data.to_csv('data/interim/Comment.csv', index=False)