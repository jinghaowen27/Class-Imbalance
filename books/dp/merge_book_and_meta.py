import sys
import pandas as pd


df_meta = pd.read_pickle('../data/meta_Books.pkl')
df_meta.set_index('pid', inplace=True)
df_books = pd.read_pickle('../data/Books.pkl')
df_books.set_index('pid', inplace=True)


merged_df = pd.merge(df_books, df_meta, on='pid', how='inner')
merged_df.to_pickle('../data/merged_book.pkl')


merged_df['price'] = merged_df['price'].clip(upper=5000)
len(merged_df[merged_df['price']>4000])

# Convert the 'Timestamp' column from milliseconds to datetime
merged_df['timestamp'] = pd.to_datetime(merged_df['timestamp'], unit='ms')

# Create new columns for month and day of the week
merged_df['month'] = merged_df['timestamp'].dt.month
merged_df['weekday'] = merged_df['timestamp'].dt.day_name()

merged_df.rename(columns={'rating_x': 'rating'}, inplace=True)
merged_df.rename(columns={'rating_y': 'book_rating'}, inplace=True)
merged_df.rename(columns={'rating_num': 'book_rating_num'}, inplace=True)

merged_df['rating'] = merged_df['rating'].astype('int8')
merged_df.head()

merged_df['book_rating_num'].fillna(1, inplace=True)

merged_df['book_rating_num'] = merged_df['book_rating_num'].astype('int32')

merged_df['vote'].max()

merged_df['weekday'] = merged_df['weekday'].astype('string')

merged_df['month'] = merged_df['month'].astype('int8')


merged_df.to_pickle('../data/merged_book.pkl')
