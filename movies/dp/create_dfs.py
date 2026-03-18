import pandas as pd
import sys
print(sys.executable)


# from the data source ml-32m.zip
df_tags = pd.read_csv('../data/ml-32m/tags.csv')
df_tags['tag_datetime'] = pd.to_datetime(df_tags['timestamp'], unit='s')
df_tags['tag_year'] = df_tags['tag_datetime'].dt.year
df_tags['tag_month'] = df_tags['tag_datetime'].dt.month
df_tags['tag_weekday'] = df_tags['tag_datetime'].dt.weekday
df_tags = df_tags.drop('timestamp', axis=1)
df_tags['userId'] = df_tags['userId'].astype('int32')
df_tags['movieId'] = df_tags['movieId'].astype('int32')
df_tags['tag'] = df_tags['tag'].astype('string')
df_tags


df_movies = pd.read_csv('../data/ml-32m/movies.csv')
df_movies[['genres_1', 'genres_2', 'genres_3']] = df_movies['genres'].str.split('|', n=2, expand=True)

# Strip whitespace from the new columns
df_movies['genres_1'] = df_movies['genres_1'].fillna('').str.strip()
df_movies['genres_1'] = df_movies['genres_1'].str.strip()
df_movies['genres_2'] = df_movies['genres_2'].fillna('').str.strip()
df_movies['genres_2'] = df_movies['genres_2'].str.strip()
df_movies['genres_3'] = df_movies['genres_3'].fillna('').str.strip()
df_movies['genres_3'] = df_movies['genres_3'].str.strip()
df_movies['title'] = df_movies['title'].astype('string')
df_movies['genres'] = df_movies['genres'].astype('string')
df_movies['genres_1'] = df_movies['genres_1'].astype('string')
df_movies['genres_2'] = df_movies['genres_2'].astype('string')
df_movies['genres_3'] = df_movies['genres_3'].astype('string')
df_movies['movieId'] = df_movies['movieId'].astype('int32')



df_ratings = pd.read_csv('../data/ml-32m/ratings.csv')

df_ratings['datetime'] = pd.to_datetime(df_ratings['timestamp'], unit='s')
df_ratings['year'] = df_ratings['datetime'].dt.year
df_ratings['month'] = df_ratings['datetime'].dt.month
df_ratings['weekday'] = df_ratings['datetime'].dt.weekday
df_ratings = df_ratings.drop('timestamp', axis=1)
df_ratings['userId'] = df_ratings['userId'].astype('int32')
df_ratings['movieId'] = df_ratings['movieId'].astype('int32')
df_ratings['rating'] = df_ratings['rating'].astype('float32')



df_tags.to_pickle('../data/tags.pkl')
df_movies.to_pickle('../data/movies.pkl')
df_ratings.to_pickle('../data/ratings.pkl')



value_counts = df_ratings['rating'].value_counts()
percentage = (value_counts / len(df_ratings)) * 100
result = pd.DataFrame({'Count': value_counts, 'Percentage': percentage})
print(result)






