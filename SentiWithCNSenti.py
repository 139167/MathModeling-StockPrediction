from cnsenti import Sentiment
import string
import pandas as pd

df = pd.read_csv('./Comment.csv')

senti = Sentiment(
    pos="./pos.txt",
    neg="./neg.txt",
    merge=True
)

comments = df['post_title']

