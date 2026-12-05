# main_v2 is made to demonstrate overfitting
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

# No Community Code
data = pd.read_csv("yyc_pv_reduced.csv")
df = data[["ASSESSMENT_CLASS", "YEAR_OF_CONSTRUCTION", "PROPERTY_TYPE",
           "LAT", "LON", "LAND_SIZE_SF", "ASSESSED_VALUE"]].copy()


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


df = pd.get_dummies(df, columns=["ASSESSMENT_CLASS", "PROPERTY_TYPE"], dtype=np.float32)

# Split into train test data
train = df.sample(frac=5/6, random_state=33)
test = df.drop(train.index)


features = [c for c in df.columns if c not in "ASSESSED_VALUE"]
train_x, test_x = train[features], test[features]
scale = 1e6
train_y, test_y = train["ASSESSED_VALUE"] / scale, test["ASSESSED_VALUE"] / scale

# Only normalize the continuous columns; leave dummies as 0/1
cont = ["YEAR_OF_CONSTRUCTION", "LAT", "LON", "LOG_LAND"]
mu, sd = train_x[cont].mean(), train_x[cont].std()
train_x, test_x = train_x.copy(), test_x.copy()
train_x[cont] = (train_x[cont] - mu) / sd
test_x[cont] = (test_x[cont] - mu) / sd

# Num in recieves onne row of numeric features per house, comm in recives a single integer per house,
# representing community code
num_in  = layers.Input(shape=(train_x.shape[1],), name="num")


# Many layers so the models memorizes training data
x = layers.Dense(512, activation="relu")(num_in)
x = layers.Dense(512, activation="relu")(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dense(128, activation="relu")(x)
out = layers.Dense(1)(x)

model = tf.keras.Model([num_in], out)

model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
              loss='mae',
              metrics=['mse'])

# No early stopping, high number of epochs and low batch_size
h = model.fit(train_x.astype("float32"), train_y,
              validation_split=0.2, epochs=200, batch_size=16)

# Evaluate in dollars
pred = model.predict([test_x.astype("float32")]).ravel() * scale
true = test["ASSESSED_VALUE"].values
ape = np.abs(pred - true) / true
print("Median abs % error:", np.median(ape))
print("MAE ($):", np.mean(np.abs(pred - true)))
train_mean = train["ASSESSED_VALUE"].mean()
train_median = train["ASSESSED_VALUE"].median()
print("Baseline MAE (predict train mean):  ", np.mean(np.abs(true - train_mean)))
print("Baseline MAE (predict train median):", np.mean(np.abs(true - train_median)))
# Baseline: predict the median
print("Baseline median abs % error:", np.median(np.abs(true.mean() - true) / true))

# Plot the learning curve
plt.plot(h.history["loss"], label="train loss")
plt.plot(h.history["val_loss"], label="val loss")
plt.xlabel("Epoch"); plt.ylabel("MAE ($ millions)")
plt.legend(); plt.show()