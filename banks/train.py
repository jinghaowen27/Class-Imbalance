import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
from dlrm_s_pytorch import DLRM_Net
from datetime import datetime
import random
import os


# set random seed value
seed_value = 42
np.random.seed(seed_value)
torch.manual_seed(seed_value)
random.seed(seed_value)
if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)  # for multi-GPU        
        # Additional settings for reproducibility
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False    
# Set environment variable for any other libraries
os.environ['PYTHONHASHSEED'] = str(seed_value)



train_df = pd.read_pickle('./data/train_bank_dataset.pkl')
# df = pd.read_pickle('./data/balanced_under_train_bank_dataset.pkl')
# df = pd.read_pickle('./data/balanced_under_over_train_bank_dataset.pkl')
# df = pd.read_pickle('./data/balanced_over_train_bank_dataset.pkl')
# train_df = df.sample(frac=1, random_state=seed_value).reset_index(drop=True)
train_size = len(train_df)
print("train_size", train_size)


class BankDataset(IterableDataset):
    def __init__(self, dataframe, batch_size=32):
        self.df = dataframe
        self.dense_cols = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
        self.sparse_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']
        self.y_col = ['y']
        self.batch_size = batch_size

    def __iter__(self):
        batch_x1, batch_x2, batch_off, batch_y = [], [], [], []
        df = self.df
        dense_cols = self.dense_cols
        sparse_cols = self.sparse_cols
        y_col = self.y_col 
        batch_size = self.batch_size

        dense_values = df[dense_cols].values.astype('float32')
        sparse_values = df[sparse_cols].values.astype('int32')
        y_values = df[y_col].values.astype('int64')
        
        # Calculate number of full batches and remaining samples
        n_samples = len(df)
        n_batches = n_samples // batch_size
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = start_idx + batch_size
            
            # Create tensors directly from numpy slices
            dense_tensor = torch.from_numpy(dense_values[start_idx:end_idx])
            sparse_tensor = torch.from_numpy(sparse_values[start_idx:end_idx]).T
            
            # Create offset tensor more efficiently
            offset_tensor = torch.stack([
                torch.arange(batch_size, dtype=torch.int16) 
                for _ in range(len(sparse_cols))
            ])
            
            y_tensor = torch.from_numpy(y_values[start_idx:end_idx]).squeeze()
            
            yield dense_tensor, sparse_tensor, offset_tensor, y_tensor
        
        # Handle remaining samples
        remaining = n_samples % batch_size
        if remaining > 0:
            start_idx = n_batches * batch_size
            
            dense_tensor = torch.from_numpy(dense_values[start_idx:])
            sparse_tensor = torch.from_numpy(sparse_values[start_idx:]).T
            
            offset_tensor = torch.stack([
                torch.arange(remaining, dtype=torch.int16) 
                for _ in range(len(sparse_cols))
            ])
            
            y_tensor = torch.from_numpy(y_values[start_idx:]).squeeze()
            
            yield dense_tensor, sparse_tensor, offset_tensor, y_tensor


def createModel():
    dlrm = DLRM_Net(
        m_spa=args.embedding_size,
        ln_emb=args.ln_emb,
        ln_bot=args.mlp_bot,
        ln_top=args.mlp_top,
        arch_interaction_op=args.interaction_op,
        arch_interaction_itself=args.interaction_itself,
    )
    # Define the initialization function
    def initialize_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0, std=0.01)
            
    # Apply the initialization function to the model
    dlrm.apply(initialize_weights)
    return dlrm

def get_dataloaders(train_df):    
    # Train and Test dataloaders
    train_dataset = BankDataset(dataframe=train_df, batch_size = args.batch_size)
    train_dataloader = DataLoader(dataset=train_dataset, shuffle=False, batch_size=None )
    return train_dataloader 


def train_model(model, data_loader, device='cuda'):
    # Loss function and optimizer
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    # Training loop
    for epoch in range(args.num_epochs):
        # Training phase
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        for i, (dense, sparse, offset, Y) in enumerate(train_dataloader):
            # Move data to device
            dense = dense.to(device)
            sparse = sparse.to(device)
            offset = offset.to(device)
            Y = Y.to(device)   
            # print(dense.shape, sparse.shape, offset.shape,  Y.shape)
            optimizer.zero_grad()
            outputs = model(dense, offset, sparse)
            loss = loss_fn(outputs, Y)
            # Backward pass
            loss.backward()
            optimizer.step()
            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += Y.size(0)
            correct += predicted.eq(Y).sum().item()

            if i % args.print_freq == 0:
                current_datetime = datetime.now().strftime("%Y%m%d_%H%M%S")
                msg = (f'Epoch: [{epoch + 1}/{args.num_epochs}][{i*args.batch_size}/{train_size}] '
                       f'Loss: {loss.item():.4f} '
                       f'Acc: {100. * correct / total:.2f}% - '
                       f'{current_datetime}')
                print(msg)
                with open('progress.txt', 'a') as file:
                    print(msg, file=file)



class Args:
    def __init__(self):
        #
        size_sparse_features = np.array([np.int64(12+1), np.int64(3+1), np.int64(3+1),np.int64(2+1), 
                                         np.int64(2+1), np.int64(2+1), np.int64(3+1), np.int64(12+1),
                                         np.int64(4+1), np.int64(2+1)
                                        ])
        # Model parameters
        self.embedding_size = 24  
        self.mlp_bot = np.array([7, 64, 32, 8])  # Bottom MLP architecture
        self.mlp_top = np.array([386, 64, 2])  # Top MLP architecture
        self.ln_emb = size_sparse_features  # sparse feature dimensions
        self.interaction_op = 'dot'
        self.interaction_itself = False

        # Training parameters
        self.num_epochs = 1
        self.batch_size = 512
        self.learning_rate = 0.005
        self.print_freq = 50

args = Args()



model = createModel()
train_dataloader = get_dataloaders(train_df)


if __name__ == "__main__":
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    train_model(model, train_dataloader, device)

    torch.save(model.state_dict(), 'model_e1.pth')
    #torch.save(model.state_dict(), 'model_balanced_under_e1.pth')
    #torch.save(model.state_dict(), 'model_balanced_under_over_e1.pth')
    #torch.save(model.state_dict(), 'model_balanced_over_e1.pth')



