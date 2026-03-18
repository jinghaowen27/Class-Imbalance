import pandas as pd
import sys

df_tags = pd.read_pickle('../data/tags.pkl')
df_movies = pd.read_pickle('../data/movies.pkl')
df_ratings = pd.read_pickle('../data/ratings.pkl')


df_tags = df_tags.drop(['tag_datetime','tag_year','tag_month','tag_weekday'], axis=1)

merged_df = pd.merge(df_ratings, df_tags, on=['userId', 'movieId'], how='left')
# Fill NaN values in the 'tag' column with an empty string
merged_df['tag'].fillna('', inplace=True)

merged_df = pd.merge(merged_df, df_movies, on=['movieId'], how='left')
merged_df[['title', 'genres', 'genres_1', 'genres_2', 'genres_3']].fillna('', inplace=True)


merged_df.to_pickle('../data/merged_movies.pkl')


