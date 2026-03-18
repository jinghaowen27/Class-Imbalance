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


train_df = pd.read_pickle('./data/even_dist_train_bank_dataset.pkl')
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



def group_and_average_losses(losses, labels):
    # Get unique labels
    unique_labels = torch.unique(labels)
    
    # Create dictionaries to store results
    grouped_losses = {}
    grouped_counts = {}
    group_averages = {}
    group_means = []
    
    # Group losses and calculate averages
    for label in unique_labels:
        # Create mask for current label
        mask = (labels == label)
        # Get losses for current label
        label_losses = losses[mask]
        # Calculate average for current group (keeping gradients)
        group_avg = label_losses.mean()
        count = len(label_losses)

        # Store results
        grouped_losses[label.item()] = label_losses
        grouped_counts[label.item()] = count
        group_averages[label.item()] = group_avg  # Store tensor instead of float
        group_means.append(group_avg)
          
    # Calculate overall average of group averages
    # print(f'torch.stack(group_means): {torch.stack(group_means)}')
    # print(f'losses: {losses.grad_fn}')
    #overall_average =  torch.stack(group_means).mean()
    overall_average =  (group_means[0] + group_means[1] ) / 2
    
    return grouped_losses, grouped_counts, group_averages, overall_average

###
# Classwise Average Loss Function
###
class CALFCrossEntropyLoss(torch.nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction
        self.index = 0
    
    def forward(self, predictions, targets):
        # Standard cross entropy loss calculation for each sample
        log_probs = F.log_softmax(predictions, dim=1)
        losses = F.nll_loss(log_probs, targets, reduction='none')  # shape: (batch_size,)        
        grouped_losses, grouped_counts, group_avgs, overall_avg= group_and_average_losses(losses, targets)
        balanced_mean_losses = overall_avg

        self.index += 1
        # if (self.index % 10) == 0 :
        #    print(", ".join([f"{label}:{avg:.4f}" for label, avg in group_avgs.items()]))
        # Apply reduction
        if self.reduction == 'mean':
            return balanced_mean_losses # losses.mean() 
        elif self.reduction == 'sum':
            return losses.sum()
        else:  # 'none'
            return losses


def focal_loss(input_values, gamma):
    """Computes the focal loss"""
    p = torch.exp(-input_values)
    loss = (1 - p) ** gamma * input_values
    return loss.mean()

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2):
        super(FocalLoss, self).__init__()
        assert gamma >= 0
        self.gamma = gamma
        self.weight = weight

    def forward(self, input, targets):
        class_counts = torch.bincount(targets)
        reverse_w = 1 / (class_counts.float() + 1e-6) 
        return focal_loss(F.cross_entropy(input, targets), self.gamma)


class EffectiveNumberCrossEntropyLoss(torch.nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction
        self.B = 0.999
        self.index = 0

    def forward(self, predictions, targets):
        class_counts = torch.bincount(targets)
        # Effective Number
        b = torch.tensor(self.B, device=targets.device)
        e = (1 - b) / (1 - torch.pow(b, (class_counts.float() + 0.1) ))
        num_class = class_counts.size(0)
        normal_e = e / e.sum()
        #we = normal_e * num_class
        #print(f'e: {e}; num_class: {num_class}; \n normal_e: {normal_e}')
        llss = F.cross_entropy(predictions, targets, normal_e)
        return llss


def train_model(model, data_loader, device='cuda'):
    # Loss function and optimizer
    #loss_fn = FocalLoss()
    #loss_fn = EffectiveNumberCrossEntropyLoss()
    loss_fn = CALFCrossEntropyLoss()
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
        self.print_freq = 10

args = Args()


model = createModel()
train_dataloader = get_dataloaders(train_df)




if __name__ == "__main__":
    device = 'cuda:2' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    train_model(model, train_dataloader, device)
    torch.save(model.state_dict(), 'model_books_evendist_CALF_e1.pth')




