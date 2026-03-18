import pandas as pd
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import IterableDataset
from sklearn.preprocessing import StandardScaler


df = pd.read_pickle('../data/merged_book.pkl')


print(df['price'].isna().sum())
print(df['book_rating'].isna().sum())


df_new = pd.DataFrame()
df_new['rating'] = df['rating']
df_new['purchase'] = df['purchase']
df_new['vote'] = df['vote']
df_new['book_rating'] = df['book_rating']
df_new['book_rating_num'] = df['book_rating_num']
df_new['price'] = df['price']
df_new['month'] = df['month']


encoder = LabelEncoder()
col_value = df.index
df_new['pid'] = encoder.fit_transform(col_value)
sparse_cols = ['uid', 'author', 'cate1', 'cate2', 'weekday']
for col in sparse_cols:
    # Label encode categories
    encoder = LabelEncoder()
    df_new[col] = encoder.fit_transform(df[col].astype(str))


# Using separate scalers
vote_scaler = StandardScaler()
book_rating_scaler = StandardScaler()
book_rating_num_scaler = StandardScaler()
price_scaler = StandardScaler()

df_new['vote'] = vote_scaler.fit_transform(df_new[['vote']])
df_new['book_rating'] = book_rating_scaler.fit_transform(df_new[['book_rating']])
df_new['book_rating_num'] = book_rating_num_scaler.fit_transform(df_new[['book_rating_num']])
df_new['price'] = price_scaler.fit_transform(df_new[['price']])


df_new['rating'].replace({0: 1}, inplace=True)


df_new.to_pickle('../data/standardized_books.pkl')


# show rating distribution
value_counts = df_new['rating'].value_counts()
percentage = (value_counts / len(df_new)) * 100
result = pd.DataFrame({'Count': value_counts, 'Percentage': percentage})
print(result)






