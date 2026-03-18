import numpy as np
import pandas as pd
import torch
from torch.utils.data import IterableDataset, DataLoader
from dlrm_s_pytorch import DLRM_Net
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
from datetime import datetime
import seaborn as sns



test_df = pd.read_pickle('./data/balanced_test_bank_dataset.pkl')
# test_df = pd.read_pickle('./data/test_bank_dataset.pkl') # imbalanaced test dataset
test_data_size = len(test_df)
print(test_data_size)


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
    return dlrm


def evaluate_model(model, data_loader, device='cuda'):
    """
    Evaluate a PyTorch model using various metrics.    
    Returns:
        dict: Dictionary containing various evaluation metrics
    """
    model.eval()  # Set model to evaluation mode
    all_predictions = []
    all_labels = []
    correct = 0
    total = 0
    with torch.no_grad():
        for i, (dense, sparse, offset, labels) in enumerate(data_loader): 
            dense = dense.to(device)
            sparse = sparse.to(device)
            offset = offset.to(device)
            labels = labels.to(device)
            
            # Get model predictions
            outputs = model(dense, offset, sparse)
            _, predicted = torch.max(outputs.data, 1)
            
            # Store predictions and labels
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            if i % args.print_freq == 0:
                current_datetime = datetime.now().strftime("%Y%m%d_%H%M%S")
                msg = (f'Epoch: [{i*args.batch_size}/{test_data_size}] '
                       f'Acc: {100. * correct / total:.2f}% - '
                       f'{current_datetime}')
                print(msg)
                with open('eval_progress_reg.txt', 'a') as file:
                    print(msg, file=file)

            #if i > 2: break
    
    # Convert lists to numpy arrays
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, 
        all_predictions, 
        average='weighted'
    )
    
    # Create confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    # Get detailed classification report
    class_report = classification_report(all_labels, all_predictions)
    
        
    # Store results
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': class_report,
        'labels': all_labels,
        'predictions': all_predictions
    }
    
    return results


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
        self.batch_size = 2048
        self.learning_rate = 0.005
        self.print_freq = 100

args = Args()



model = createModel()
# model_name = 'model_balanced_under_e1.pth'
# model_name = 'model_balanced_under_over_e1.pth'
# model_name = 'model_balanced_over_e1.pth'
# model_name = 'model_e1.pth'
model_name = 'model_evendist_CALF_e1.pth'
model.load_state_dict(torch.load(model_name))


# Move model to device
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
model = model.to(device)

test_dataset = BankDataset(dataframe=test_df, batch_size = args.batch_size)
test_dataloader = DataLoader(dataset=test_dataset, shuffle=False, batch_size=None)
results = evaluate_model(model, test_dataloader, device)



all_labels = results['labels']
all_predictions = results['predictions']
cm = confusion_matrix(all_labels, all_predictions)
# Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()


# Print results
print(f"Model name: {model_name}\n")
print(f"Accuracy: {results['accuracy']:.4f}")
print(f"Precision: {results['precision']:.4f}")
print(f"Recall: {results['recall']:.4f}")
print(f"F1 Score: {results['f1_score']:.4f}")
print("\nClassification Report:")
print(results['classification_report'])




