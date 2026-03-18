import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import sys

df_merged = pd.read_pickle('../data/merged_movies.pkl')

value_counts = df_merged['rating'].value_counts()
percentage = (value_counts / len(df_merged)) * 100
result = pd.DataFrame({'Count': value_counts, 'Percentage': percentage})
print(result)


df_merged = df_merged.drop(['datetime','title','genres_3'], axis=1)

value_counts = df_merged['rating'].value_counts()
percentage = (value_counts / len(df_merged)) * 100
result = pd.DataFrame({'Count': value_counts, 'Percentage': percentage})
print(result)


df_stand = pd.DataFrame()
encoder = LabelEncoder()
sparse_cols = ['movieId', 'tag', 'genres', 'genres_1', 'genres_2', 'rating']
for col in sparse_cols:
    # Label encode categories
    encoder = LabelEncoder()
    df_stand[col] = encoder.fit_transform(df_merged[col].astype(str))

df_stand['userId'] = df_merged['userId']
df_stand['year'] = df_merged['year']
df_stand['month'] = df_merged['month']
df_stand['weekday'] = df_merged['weekday']


df_stand = df_stand['userId', 'movieId', 'rating', 'tag', 'genres_1', 'genres_2', 'genres', 'year', 'month', 'weekday']

df_stand['rating'] = df_stand['rating'].astype('int32')
df_stand['movieId'] = df_stand['movieId'].astype('int32')
df_stand['tag'] = df_stand['tag'].astype('int32')
df_stand['genres_1'] = df_stand['genres_1'].astype('int32')
df_stand['genres_2'] = df_stand['genres_2'].astype('int32')
df_stand['genres'] = df_stand['genres'].astype('int32')


def create_time_features(df):
    """
    Create various time-based features from year and month columns.
    Returns original dataframe with new features added.
    
    Parameters:
    df: pandas DataFrame containing 'year' and 'month' columns
    
    Returns:
    DataFrame with additional time features
    """
    # Create a copy to avoid modifying the original
    df_new = df.copy()
    
    df_new['year_scaled'] = (df_new['year'] - 1990) / 35
    df_new['month_scaled'] = (df_new['month'] - 1) / 11
    
    # Cyclic Month Features
    df_new['month_sin'] = np.sin(2 * np.pi * (df_new['month']-1)/12)
    
    
    return df_new



df_stand = create_time_features(df_stand)

df_stand['year_scaled'] = df_stand['year_scaled'].astype('float32')
df_stand['month_scaled'] = df_stand['month_scaled'].astype('float32')
df_stand['month_sin'] = df_stand['month_sin'].astype('float32')

df_stand.to_pickle('../data/standardized_movies.pkl')



value_counts = df_stand['rating'].value_counts()
percentage = (value_counts / len(df_stand)) * 100
result = pd.DataFrame({'Count': value_counts, 'Percentage': percentage})
print(result)


