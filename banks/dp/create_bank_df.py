import pandas as pd
import sys


df = pd.read_csv('../data/bank-full.csv', sep=';')
df.to_pickle('../data/bank.pkl')







