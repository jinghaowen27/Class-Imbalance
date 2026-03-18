import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


df = pd.read_pickle('../data/bank.pkl')

df_new = pd.DataFrame()
encoder = LabelEncoder()
sparse_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome', 'y']
for col in sparse_cols:
    # Label encode categories
    encoder = LabelEncoder()
    df_new[col] = encoder.fit_transform(df[col].astype(str))


age_scaler = StandardScaler()
balance_scaler = StandardScaler()
day_scaler = StandardScaler()
duration_scaler = StandardScaler()
campaign_scaler = StandardScaler()
pdays_scaler = StandardScaler()
previous_scaler = StandardScaler()

df_new['age'] = age_scaler.fit_transform(df[['age']])
df_new['balance'] = balance_scaler.fit_transform(df[['balance']])
df_new['day'] = day_scaler.fit_transform(df[['day']])
df_new['duration'] = duration_scaler.fit_transform(df[['duration']])
df_new['campaign'] = campaign_scaler.fit_transform(df[['campaign']])
df_new['pdays'] = pdays_scaler.fit_transform(df[['pdays']])
df_new['previous'] = previous_scaler.fit_transform(df[['previous']])


df_new.to_pickle('../data/standardized_bank.pkl')

# Shuffle the dataframe
shuffled_df = df_new.sample(frac=1, random_state=42).reset_index(drop=True)
# Split into train and test
train_size = int(0.6 * len(shuffled_df))
train_df = shuffled_df.iloc[:train_size]
test_df = shuffled_df.iloc[train_size:]
test_size = len(test_df)
print(f'train_size: {train_size}; test_size: {test_size}; ')



test_df.to_pickle('../data/test_bank_dataset.pkl')
train_df.to_pickle('../data/train_bank_dataset.pkl')




