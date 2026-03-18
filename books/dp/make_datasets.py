import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
from dlrm_s_pytorch import DLRM_Net
from datetime import datetime
import random
import os
import sys

df = pd.read_pickle('../data/standardized_books.pkl')


# Shuffle the dataframe
shuffled_df = df.sample(frac=1, random_state=42).reset_index(drop=True)
# Split into train and test
train_size = int(0.6 * len(shuffled_df))
train_df = shuffled_df.iloc[:train_size]
test_df = shuffled_df.iloc[train_size:]
test_size = len(test_df)
print(f'train_size: {train_size}; test_size: {test_size}; ')


value_counts = train_df['rating'].value_counts()
percentage = (value_counts / len(train_df)) * 100
result = pd.DataFrame({'Count': value_counts, 'Percentage': percentage})
print(result)


value_counts = test_df['rating'].value_counts()
percentage = (value_counts / len(test_df)) * 100
result = pd.DataFrame({'Count': value_counts, 'Percentage': percentage})
print(result)


test_df.to_pickle('../data/test_book_dataset.pkl')
train_df.to_pickle('../data/train_book_dataset.pkl')






