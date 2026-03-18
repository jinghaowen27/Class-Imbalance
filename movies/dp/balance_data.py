import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter


train_df = pd.read_pickle('../data/train_movie_dataset.pkl')


# UnderSampling
df = train_df
target_size = 1051682
label_column = 'rating'

# Separate features and labels
X = df.drop(columns=[label_column])
y = df[label_column]

# First, undersample the majority class (label 5)
rus = RandomUnderSampler(sampling_strategy={
    7: target_size,
    6: target_size,
    5: target_size, 
    4: target_size,
    3: target_size,
    1: target_size,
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
balanced_df.to_pickle('../data/balanced_under_train_movie_dataset.pkl')




# Under and  Over Sampling
df = train_df
target_size = 2887332
label_column = 'rating'

# Separate features and labels
X = df.drop(columns=[label_column])
y = df[label_column]

# First, undersample the majority class (label 5)
rus = RandomUnderSampler(sampling_strategy={
    5: target_size,
    3: target_size
}, random_state=42)

X_rus, y_rus = rus.fit_resample(X, y)
    
# Then, oversample the minority classes 
ros = RandomOverSampler(sampling_strategy={
    4: target_size,        
    6: target_size,
    0: target_size,        
    1: target_size,
    2: target_size
}, random_state=42)

X_balanced, y_balanced = ros.fit_resample(X_rus, y_rus)

# Combine features and labels back into a DataFrame
balanced_df = pd.concat([
    pd.DataFrame(X_balanced, columns=X.columns),
    pd.Series(y_balanced, name=label_column)
], axis=1)
balanced_df.to_pickle('../data/balanced_under_over_train_movie_dataset.pkl')



# Over Sampling
df = train_df
target_size = 5170810
label_column = 'rating'

# Separate features and labels
X = df.drop(columns=[label_column])
y = df[label_column]
   
# Then, oversample the minority classes (labels 1, 2, 3, 4)
ros = RandomOverSampler(sampling_strategy={
    7: target_size,
    6: target_size,
    2: target_size, 
    4: target_size,
    3: target_size,
    1: target_size,
    0: target_size
}, random_state=42)

X_balanced, y_balanced = ros.fit_resample(X, y)

# Combine features and labels back into a DataFrame
balanced_df = pd.concat([
    pd.DataFrame(X_balanced, columns=X.columns),
    pd.Series(y_balanced, name=label_column)
], axis=1)

balanced_df.to_pickle('../data/balanced_over_train_movie_dataset.pkl')




test_df = pd.read_pickle('../data/test_movie_dataset.pkl')


# Balance test dataset UnderSampling
df = test_df
target_size = 703090
label_column = 'rating'

# Separate features and labels
X = df.drop(columns=[label_column])
y = df[label_column]

# First, undersample the majority class (label 5)
rus = RandomUnderSampler(sampling_strategy={
    7: target_size,
    6: target_size,
    5: target_size, 
    4: target_size,
    3: target_size,
    1: target_size,
    0: target_size
}, random_state=42)

X_balanced, y_balanced = rus.fit_resample(X, y)
# Combine features and labels back into a DataFrame
balanced_df = pd.concat([
    pd.DataFrame(X_balanced, columns=X.columns),
    pd.Series(y_balanced, name=label_column)
], axis=1)

balanced_df.to_pickle('../data/balanced_test_movie_dataset.pkl')



value_counts = balanced_df['rating'].value_counts()
percentage = (value_counts / len(balanced_df)) * 100
result = pd.DataFrame({'Count': value_counts, 'Percentage': percentage})
print(result)





