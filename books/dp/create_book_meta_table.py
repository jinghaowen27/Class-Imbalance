import json
import pandas as pd
import sys


# from the data source
file = '../data/meta_Books.jsonl'
c = 0
columns = ['pid', 'rating', 'rating_num', 'price', 'author', 'cate1', 'cate2', 't']
df = None
buffer = []
with open(file, 'r') as fp:
    for line in fp:
        c += 1
        row = {}
        item = json.loads(line.strip())
        author = item.get("author", None)
        author_name = author.get("name", "") if author is not None else ""
        category1 = item["categories"][1] if item["categories"] is not None and len(item["categories"])>1 else ""
        category2 = item["categories"][2] if item["categories"] is not None and len(item["categories"])>2 else ""
        if len(author_name)==0 and len(category1)==0 and len(category2)==0 :
            continue
        row['pid'] =item["parent_asin"]
        row['rating'] =item["average_rating"]
        row['rating_num'] =item["rating_number"]
        row['price'] = item.get("price", 0.0)
        row['author'] = author_name
        row['cate1'] = category1
        row['cate2'] = category2 
        row['t'] = item["title"] 
        # process price
        #can_convert_to_float = lambda x: True if isinstance(x, (int, float)) else (float(x) or True) if x else False
        if pd.isna(row['price']):
            row['price'] = 0.0   
        buffer.append(row)            
        if c % 400000 == 0:
            new_df = pd.DataFrame(buffer, columns=columns)
            df = new_df if df is None else pd.concat([df, new_df], ignore_index=True)
            buffer.clear()
            print('█', end='', flush=True) 

        
new_df = pd.DataFrame(buffer, columns=columns)
df = pd.concat([df, new_df], ignore_index=True)
df.to_pickle('./data/meta_Books.pkl')


df['rating'] = df['rating'].astype('float16')
df['rating_num'] = df['rating_num'].astype('int32')
df['pid'] = df['pid'].astype('string')
df['author'] = df['author'].astype('string')
df['cate1'] = df['cate1'].astype('string')
df['cate2'] = df['cate2'].astype('string')
df['t'] = df['t'].astype('string')


# clean up price
df['price'] = df['price'].replace('—', 0.0)
# Function to remove 'from' and convert to float
def remove_from_and_convert(value):
    if type(value) is float:
        return value
    if type(value) is str:
        if len(value)==0:
            v = 0.0
        else:
            v = value.replace('from ', '')
        return v
# Apply the function to the column
df['price'] = df['price'].apply(remove_from_and_convert)
# check if price column is float
non_float_rows = df[pd.to_numeric(df['price'], errors='coerce').isna()]


df['price'] = df['price'].astype('float32')
df.to_pickle('../data/meta_Books.pkl')

