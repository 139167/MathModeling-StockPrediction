import pandas as pd

data1 = pd.read_csv('./Data YYL/The Fuck.csv')
data2 = pd.read_csv('./Model/纯评论.csv')

data_add = data2['post_date']
data1['发布时间'] = data_add

print(data1)
data1.to_csv('./Data YYL/The Fuck.csv', index=False)