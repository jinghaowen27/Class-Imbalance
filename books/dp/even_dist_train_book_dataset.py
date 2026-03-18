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


train_df = pd.read_pickle('../data/train_book_dataset.pkl')
train_size = len(train_df)
print("train_size", train_size)
df = train_df



class BalancedBatchSampler:
    def __init__(self, df, label_column, batch_size=512):
        """
        Initialize the balanced batch sampler
        
        Args:
            df (pd.DataFrame): Input dataframe
            label_column (str): Name of the label column
            batch_size (int): Size of each batch
        """
        self.df = df
        self.label_column = label_column
        self.batch_size = batch_size
        
        # Calculate label distribution
        self.label_dist = df[label_column].value_counts(normalize=True)
        
        # Group indices by label
        self.label_indices = {
            label: np.where(df[label_column] == label)[0] 
            for label in self.label_dist.index
        }
        
        # Calculate samples per label in each batch
        self.samples_per_label = {
            label: int(round(batch_size * freq))
            for label, freq in self.label_dist.items()
        }
        
        # Adjust to ensure total equals batch_size
        total = sum(self.samples_per_label.values())
        if total != batch_size:
            # Add/subtract the difference from the most frequent class
            most_frequent_label = self.label_dist.index[0]
            self.samples_per_label[most_frequent_label] += (batch_size - total)
        
        # Initialize index trackers
        self.current_indices = {label: 0 for label in self.label_dist.index}
    
    def __iter__(self):
        return self
    
    def __next__(self):
        """
        Get next batch of indices while maintaining label distribution
        
        Returns:
            np.array: Array of indices for the next batch
        """
        batch_indices = []
        
        # Get indices for each label
        for label, n_samples in self.samples_per_label.items():
            label_idx = self.label_indices[label]
            current = self.current_indices[label]
            
            # If we need to wrap around
            if current + n_samples > len(label_idx):
                # Shuffle the indices for this label
                np.random.shuffle(self.label_indices[label])
                self.current_indices[label] = 0
                current = 0
            
            # Get the required number of samples
            selected_indices = label_idx[current:current + n_samples]
            batch_indices.extend(selected_indices)
            
            # Update the current index
            self.current_indices[label] = current + n_samples
        
        # Shuffle the batch indices
        np.random.shuffle(batch_indices)
        
        return np.array(batch_indices)



batch_size = 256
label_column = 'rating'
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
balanced_df.to_pickle('../data/even_dist_train_book_dataset.pkl')


print("\nBalanced Distribution:")
print(df[:512]['rating'].value_counts(normalize=False))




