import json
import pandas as pd
import sys


# data from the data source
file = '../data/Books.jsonl'
c = 0
columns = ['pid', 'uid', 'rating', 'purchase', 'vote', 'timestamp']
df = None
buffer = []

with open(file, 'r') as fp:
    for line in fp:
        c += 1
        item = json.loads(line)
        rating = item.get("rating", 0.0)
        pid = item.get("parent_asin", '')
        uid = item.get("user_id", '')
        vote = item.get("helpful_vote", 0)
        purchase = item.get("verified_purchase", False)
        timestamp = item.get("timestamp", 0)

        row = {'pid':pid, 'uid':uid, 'rating':rating , 'purchase':purchase, 'vote':vote, 'timestamp':timestamp}
        buffer.append(row)
  
        if c % (1000*1000) == 0:
            new_df = pd.DataFrame(buffer, columns=columns)
            df = new_df if df is None else pd.concat([df, new_df], ignore_index=True)
            buffer.clear()
            print('█', end='', flush=True) 
            

new_df = pd.DataFrame(buffer, columns=columns)
df = pd.concat([df, new_df], ignore_index=True)
df['rating'] = df['rating'].astype('float16')
df['uid'] = df['uid'].astype('string')
df['vote'] = df['vote'].astype('int32')
df['pid'] = df['pid'].astype('string')
print(df.dtypes)
df.to_pickle('../data/Books.pkl')
df.tail()


