import pandas as pd
from scipy import stats
# Different while using MacOS since architecture is different

# Create DataFrame
data1 = pd.read_csv('./Average-Method-Result copy.csv')
data1 = data1['idx']
data2 = pd.read_csv('./Data YYL/000016-Out copy.csv')
idxrdet = data2['IdxDRet']
cpct = data2['Change Percent']
cp = data2['Close Price']

# Probably related to date?
# Operate data, MSt remove ??? element
#               cpct, idxrdet, cp remove ??? element
# Tried, not working
# Fucking Why

df1 = pd.DataFrame({'MSt': data1, 'IdxDRet': cpct})
df2 = pd.DataFrame({'MSt': data1, 'Change Percent': idxrdet})
df3 = pd.DataFrame({'MSt': data1, 'Close Price': cp})

print(df1)
print(df2)
print(df3)

res1 = stats.spearmanr(df1['MSt'], df1['IdxDRet'])
print("Similarity MSt - Index Daily Revenue: ", res1.correlation)

res2 = stats.spearmanr(df2['MSt'], df2['Change Percent'])
print("Similarity MSt - Change Percent: ", res2.correlation)

res3 = stats.spearmanr(df3['MSt'], df3['Close Price'])
print("Similarity MSt - Close Price: ", res3.correlation)