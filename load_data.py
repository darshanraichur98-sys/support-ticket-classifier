import  pandas as pd
import re

from narwhals.selectors import string

df = pd.read_csv(r"data/dataset.csv")
print(df.shape)
print(df.head())
print(df["category"].value_counts())
df = df.dropna(subset=["text", "category"])



def clean_text (text):
    text= str(text).lower()
    text= re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return  text

df["clean_text"]=  df["text"].apply(clean_text)
