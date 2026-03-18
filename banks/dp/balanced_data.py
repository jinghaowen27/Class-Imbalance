import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter


test_df = pd.read_pickle('../data/test_bank_dataset.pkl')


# UnderSampling
df = test_df
target_size = 2083
label_column = 'y'

# Separate features and labels
X = df.drop(columns=[label_column])
y = df[label_column]

# First, undersample the majority class (label 5)
rus = RandomUnderSampler(sampling_strategy={
    0: target_size
}, random_state=42)

X_balanced, y_balanced = rus.fit_resample(X, y)
# Combine features and labels back into a DataFrame
balanced_df = pd.concat([
    pd.DataFrame(X_balanced, columns=X.columns),
    pd.Series(y_balanced, name=label_column)
], axis=1)

# Print final distribution
print("Final distribution:", Counter(y_balanced))

balanced_df.to_pickle('../data/balanced_test_bank_dataset.pkl')



train_df = pd.read_pickle('../data/train_bank_dataset.pkl')
len(train_df)


# UnderSampling
df = train_df
target_size = 3206
label_column = 'y'

# Separate features and labels
X = df.drop(columns=[label_column])
y = df[label_column]

# First, undersample the majority class (label 5)
rus = RandomUnderSampler(sampling_strategy={
    0: target_size
}, random_state=42)

X_balanced, y_balanced = rus.fit_resample(X, y)
# Combine features and labels back into a DataFrame
balanced_df = pd.concat([
    pd.DataFrame(X_balanced, columns=X.columns),
    pd.Series(y_balanced, name=label_column)
], axis=1)

# Print final distribution
print("Final distribution:", Counter(y_balanced))
balanced_df.to_pickle('../data/balanced_under_train_bank_dataset.pkl')


# Under and  Over Sampling
df = train_df
target_size = 13000
label_column = 'y'

# Separate features and labels
X = df.drop(columns=[label_column])
y = df[label_column]

# First, undersample the majority class (label 5)
rus = RandomUnderSampler(sampling_strategy={
    0: target_size
}, random_state=42)

X_rus, y_rus = rus.fit_resample(X, y)
    
# Then, oversample the minority classes 
ros = RandomOverSampler(sampling_strategy={
    1: target_size
}, random_state=42)

X_balanced, y_balanced = ros.fit_resample(X_rus, y_rus)

# Combine features and labels back into a DataFrame
balanced_df = pd.concat([
    pd.DataFrame(X_balanced, columns=X.columns),
    pd.Series(y_balanced, name=label_column)
], axis=1)
balanced_df.to_pickle('../data/balanced_under_over_train_bank_dataset.pkl')


# Over Sampling
df = train_df
target_size = 23920
label_column = 'y'

# Separate features and labels
X = df.drop(columns=[label_column])
y = df[label_column]
   
# Then, oversample the minority classes (labels 1, 2, 3, 4)
ros = RandomOverSampler(sampling_strategy={
    1: target_size
}, random_state=42)

X_balanced, y_balanced = ros.fit_resample(X, y)

# Combine features and labels back into a DataFrame
balanced_df = pd.concat([
    pd.DataFrame(X_balanced, columns=X.columns),
    pd.Series(y_balanced, name=label_column)
], axis=1)

balanced_df.to_pickle('../data/balanced_over_train_bank_dataset.pkl')






