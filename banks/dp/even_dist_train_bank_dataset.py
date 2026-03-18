import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
from dlrm_s_pytorch import DLRM_Net
from datetime import datetime
import random
import os


train_df = pd.read_pickle('../data/train_bank_dataset.pkl')
train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)
train_size = len(train_df)
print("train_size", train_size)


df = train_df

batch_size = 32
label_column = 'y'
label_counts = df[label_column].value_counts()

# Get indices for each label
label_indices = {
    label: np.where(df[label_column] == label)[0]
    for label in label_counts.index
}

# Shuffle indices for each label
for indices in label_indices.values():
    np.random.shuffle(indices)

# Create lists to store batch indices
all_batches = []
current_positions = {label: 0 for label in label_counts.index}

# Process full batches
remaining_rows = {label: len(indices) for label, indices in label_indices.items()}
total_remaining = sum(remaining_rows.values())

while total_remaining > 0:
    batch_indices = []
    
    # Calculate proportion for this batch
    batch_size_to_use = min(batch_size, total_remaining)
    target_props = {
        label: count / total_remaining * batch_size_to_use
        for label, count in remaining_rows.items()
    }
    
    # Round to integers while maintaining total
    target_counts = {label: int(prop) for label, prop in target_props.items()}
    total_allocated = sum(target_counts.values())
    
    # Distribute any remaining slots
    while total_allocated < batch_size_to_use:
        # Find label with highest fractional part that still has rows
        fractional_parts = {
            label: target_props[label] - target_counts[label]
            for label in target_props
            if remaining_rows[label] > target_counts[label]
        }
        if not fractional_parts:
            break
        label_to_increment = max(fractional_parts.items(), key=lambda x: x[1])[0]
        target_counts[label_to_increment] += 1
        total_allocated += 1
    
    # Collect indices for this batch
    for label, count in target_counts.items():
        if count > 0:
            start_pos = current_positions[label]
            end_pos = start_pos + count
            indices = label_indices[label][start_pos:end_pos]
            batch_indices.extend(indices)
            current_positions[label] = end_pos
            remaining_rows[label] -= count
    
    # Shuffle batch indices
    np.random.shuffle(batch_indices)
    all_batches.extend(batch_indices)
    
    total_remaining = sum(remaining_rows.values())

# Create final balanced dataframe
balanced_df = df.iloc[all_batches].reset_index(drop=True)



balanced_df.to_pickle('../data/even_dist_train_bank_dataset.pkl')




