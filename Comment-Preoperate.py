import pandas as pd

data = pd.read_csv('./Comment-Fixed.csv')

data = data[['post_date', 'post_title']]

data.to_csv('./Comment.csv', index=False)