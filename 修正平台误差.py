import pandas as pd
import tqdm

data1 = pd.read_excel('./Data YYL/000016_正文情感分析_20250122121256344.xlsx')
data2 = pd.read_excel('./Data YYL/Comment-同长度.xlsx')

print(data1)
print(data2)

# Create a new column in data1 to store the matched post_date
data1['matched_post_date'] = None

# Iterate over rows in data1
for index, row in tqdm.tqdm(data1.iterrows()):
    # Find matching rows in data2
    match = data2[data2['post_title'] == row['正文']]

    # If a match is found, add the post_date to data1
    if not match.empty:
        data1.at[index, 'matched_post_date'] = match['post_date'].iloc[0]

print(data1)
data1.to_excel('./Data YYL/000016_正文情感分析_20250122121256344.xlsx', index=False)