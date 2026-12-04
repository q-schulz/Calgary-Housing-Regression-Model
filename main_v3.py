# Lowest Possible MAE without splitting models
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# (For testing purposes)
tf.keras.utils.set_random_seed(0)

print(tf.__version__)
columnNames = ["ADDRESS", "COMM_CODE", "COMM_NAME", "ASSESSMENT_CLASS", "ASSESSMENT_CLASS_DESCRIPTION",
               "YEAR_OF_CONSTRUCTION", "PROPERTY_TYPE","LAT", "LON", "LAND_SIZE_SM", "LAND_SIZE_SF", "ASSESSED_VALUE"]

data = pd.read_csv("yyc_pv.csv")
df = data[["ASSESSMENT_CLASS", "YEAR_OF_CONSTRUCTION", "PROPERTY_TYPE",
           "LAT", "LON", "LAND_SIZE_SF","COMM_CODE", "ASSESSED_VALUE"]].copy()


# Clean: drop rows with no target or non-positive values
df = df.dropna(subset=["ASSESSED_VALUE", "LAT", "LON", "LAND_SIZE_SF"])
df = df[(df.ASSESSED_VALUE > 0) & (df.LAND_SIZE_SF > 0)]

# Year of construction: flag missing/zero, fill with median
df["HAS_YEAR"] = (df.YEAR_OF_CONSTRUCTION.fillna(0) > 1800).astype(int)
median_year = df.loc[df.HAS_YEAR == 1, "YEAR_OF_CONSTRUCTION"].median()
df.loc[df.HAS_YEAR == 0, "YEAR_OF_CONSTRUCTION"] = median_year

# Log-transform skewed variables
df["LOG_LAND"] = np.log1p(df.LAND_SIZE_SF)
df = df.drop(columns=["LAND_SIZE_SF"])
# df["LOG_VALUE"] = np.log1p(df.ASSESSED_VALUE)

df = pd.get_dummies(df, columns=["ASSESSMENT_CLASS", "PROPERTY_TYPE"], dtype=np.float32)

# Split into train test data
train = df.sample(frac=5/6, random_state=33)
test = df.drop(train.index)

# Convert each unique community code to an integer and store in a dictionary
vocab = {c: i + 1 for i, c in enumerate(sorted(train["COMM_CODE"].unique()))}  # 0 = unseen

# Convert each row's community code to the integer from vocab dictionary, null values are 0
train_c = train["COMM_CODE"].map(vocab).fillna(0).astype("int32").values
test_c  = test["COMM_CODE"].map(vocab).fillna(0).astype("int32").values

# features = [c for c in df.columns if c not in ("ASSESSED_VALUE", "LOG_VALUE", "COMM_CODE")]
features = [c for c in df.columns if c not in ("ASSESSED_VALUE",  "COMM_CODE")]
train_x, test_x = train[features], test[features]
# train_y, test_y = train["LOG_VALUE"], test["LOG_VALUE"]
scale = 1e6
train_y, test_y = train["ASSESSED_VALUE"] / scale, test["ASSESSED_VALUE"] / scale

# Only normalize the continuous features
cont = ["YEAR_OF_CONSTRUCTION", "LAT", "LON", "LOG_LAND"]
mu, sd = train_x[cont].mean(), train_x[cont].std()
train_x, test_x = train_x.copy(), test_x.copy()
train_x[cont] = (train_x[cont] - mu) / sd
test_x[cont] = (test_x[cont] - mu) / sd

# Num in recieves onne row of numeric features per house, comm in recives a single integer per house,
# representing community code
num_in  = layers.Input(shape=(train_x.shape[1],), name="num")
comm_in = layers.Input(shape=(1,), dtype="int32", name="comm")

# Create lookup table, one row per community and 0 for unseen each row holds 8 numbers
emb = layers.Embedding(input_dim=len(vocab) + 1, output_dim=8)(comm_in)
emb = layers.Flatten()(emb)

# Concatenate the numeric features with community code vector
x = layers.Concatenate()([num_in, emb])
x = layers.Dense(128, activation="relu")(x)
x = layers.Dense(64, activation="relu")(x)
out = layers.Dense(1)(x)

model = tf.keras.Model([num_in, comm_in], out)

model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
              loss='mae',
              metrics=['mse'])
h = model.fit([train_x.astype("float32"),train_c], train_y,
              validation_split=0.2, epochs=40, batch_size=256,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
# Evaluate in dollars
pred = model.predict([test_x.astype("float32"), test_c]).ravel() * scale
true = test["ASSESSED_VALUE"].values
ape = np.abs(pred - true) / true
print("Median abs % error:", np.median(ape))
print("MAE ($):", np.mean(np.abs(pred - true)))

# Baseline: predict the median
print("Baseline median abs % error:", np.median(np.abs(true.mean() - true) / true))

# Plot the learning curve
plt.plot(h.history["loss"], label="train loss")
plt.plot(h.history["val_loss"], label="val loss")
plt.xlabel("Epoch"); plt.ylabel("MAE ($ millions)")
plt.ylim(0.1,0.7)
plt.legend(); plt.show()


