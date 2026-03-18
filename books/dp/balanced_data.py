import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter


# from make_datasets.py
train_df = pd.read_pickle('../data/train_book_dataset.pkl')


##############
# UnderSampling
##############

df = train_df
target_size = 636387
label_column = 'rating'

# Separate features and labels
X = df.drop(columns=[label_column])
y = df[label_column]

# First, undersample the majority class (label 5)
rus = RandomUnderSampler(sampling_strategy={
    5: target_size,
    4: target_size,
    1: target_size,        
    3: target_size
}, random_state=42)

X_balanced, y_balanced = rus.fit_resample(X, y)
# Combine features and labels back into a DataFrame
balanced_df = pd.concat([
    pd.DataFrame(X_balanced, columns=X.columns),
    pd.Series(y_balanced, name=label_column)
], axis=1)

# Print final distribution
print("Final distribution:", Counter(y_balanced))

balanced_df.to_pickle('../data/balanced_under_train_book_dataset.pkl')


##############
# Under and  Over Sampling
##############

df = train_df
target_size = 2735220
label_column = 'rating'

# Separate features and labels
X = df.drop(columns=[label_column])
y = df[label_column]

# First, undersample the majority class (label 5)
rus = RandomUnderSampler(sampling_strategy={
    5: target_size,
}, random_state=42)

X_rus, y_rus = rus.fit_resample(X, y)
    
# Then, oversample the minority classes (labels 1, 2, 3, 4)
ros = RandomOverSampler(sampling_strategy={
    1: target_size,        
    3: target_size,
    2: target_size
}, random_state=42)

X_balanced, y_balanced = ros.fit_resample(X_rus, y_rus)

# Combine features and labels back into a DataFrame
balanced_df = pd.concat([
    pd.DataFrame(X_balanced, columns=X.columns),
    pd.Series(y_balanced, name=label_column)
], axis=1)

value_counts = balanced_df['rating'].value_counts()
percentage = (value_counts / len(balanced_df)) * 100
result = pd.DataFrame({'Count': value_counts, 'Percentage': percentage})
print(result)

balanced_df.to_pickle('../data/balanced_under_over_train_book_dataset.pkl')


##############
# Over Sampling
##############
df = train_df
target_size = 11965168
label_column = 'rating'

# Separate features and labels
X = df.drop(columns=[label_column])
y = df[label_column]
   
# Then, oversample the minority classes (labels 1, 2, 3, 4)
ros = RandomOverSampler(sampling_strategy={
    4: target_size,  
    1: target_size, 
    3: target_size,
    2: target_size
}, random_state=42)

X_balanced, y_balanced = ros.fit_resample(X, y)

# Combine features and labels back into a DataFrame
balanced_df = pd.concat([
    pd.DataFrame(X_balanced, columns=X.columns),
    pd.Series(y_balanced, name=label_column)
], axis=1)

value_counts = balanced_df['rating'].value_counts()
percentage = (value_counts / len(balanced_df)) * 100
result = pd.DataFrame({'Count': value_counts, 'Percentage': percentage})
print(result)

balanced_df.to_pickle('../data/balanced_over_train_book_dataset.pkl')


### for test set
test_df = pd.read_pickle('../data/test_book_dataset.pkl')

# UnderSampling
df = test_df
target_size = 423666
label_column = 'rating'

# Separate features and labels
X = df.drop(columns=[label_column])
y = df[label_column]

# First, undersample the majority class (label 5)
rus = RandomUnderSampler(sampling_strategy={
    5: target_size,
    4: target_size,
    1: target_size,        
    3: target_size
}, random_state=42)

X_balanced, y_balanced = rus.fit_resample(X, y)
# Combine features and labels back into a DataFrame
balanced_df = pd.concat([
    pd.DataFrame(X_balanced, columns=X.columns),
    pd.Series(y_balanced, name=label_column)
], axis=1)

# Print final distribution
print("Final distribution:", Counter(y_balanced))


len(balanced_df)

balanced_df.to_pickle('../data/balanced_test_book_dataset.pkl')









