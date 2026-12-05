# Creates a new copy of the csv data with around 600 samples instead of 600,000
import pandas as pd

data = pd.read_csv("yyc_pv.csv")

df = data.copy()

# Reduce the size of the dataset to around 600 samples
df = df.sample(frac=0.001, random_state=12)

df.to_csv("yyc_pv_reduced.csv")