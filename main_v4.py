# Lowest Possible MAE while splitting models on ASSESMENT_CLASS RE/NR
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
import numpy as np

# (For testing purposes)
tf.keras.utils.set_random_seed(0)

print(tf.__version__)
columnNames = ["ADDRESS", "COMM_CODE", "COMM_NAME", "ASSESSMENT_CLASS", "ASSESSMENT_CLASS_DESCRIPTION",
               "YEAR_OF_CONSTRUCTION", "PROPERTY_TYPE","LAT", "LON", "LAND_SIZE_SM", "LAND_SIZE_SF", "ASSESSED_VALUE"]

data = pd.read_csv("yyc_pv.csv")
df_NR = data[["ASSESSMENT_CLASS", "YEAR_OF_CONSTRUCTION", "PROPERTY_TYPE",
           "LAT", "LON", "LAND_SIZE_SF","COMM_CODE", "ASSESSED_VALUE"]].copy()
df_RE = data[["ASSESSMENT_CLASS", "YEAR_OF_CONSTRUCTION", "PROPERTY_TYPE",
           "LAT", "LON", "LAND_SIZE_SF","COMM_CODE", "ASSESSED_VALUE"]].copy()

# Filter non-residential dataset
df_NR = df_NR[df_NR['ASSESSMENT_CLASS'] == 'NR']

# Filter residential dataset
df_RE = df_RE[df_RE['ASSESSMENT_CLASS'] == 'RE']

# Clean: drop rows with no target or non-positive values
df_NR = df_NR.dropna(subset=["ASSESSED_VALUE", "LAT", "LON", "LAND_SIZE_SF"])
df_NR = df_NR[(df_NR.ASSESSED_VALUE > 0) & (df_NR.LAND_SIZE_SF > 0)]

df_RE = df_RE.dropna(subset=["ASSESSED_VALUE", "LAT", "LON", "LAND_SIZE_SF"])
df_RE = df_RE[(df_RE.ASSESSED_VALUE > 0) & (df_RE.LAND_SIZE_SF > 0)]

# Year of construction: flag missing/zero, fill with median
df_NR["HAS_YEAR"] = (df_NR.YEAR_OF_CONSTRUCTION.fillna(0) > 1800).astype(int)
median_year = df_NR.loc[df_NR.HAS_YEAR == 1, "YEAR_OF_CONSTRUCTION"].median()
df_NR.loc[df_NR.HAS_YEAR == 0, "YEAR_OF_CONSTRUCTION"] = median_year

df_RE["HAS_YEAR"] = (df_RE.YEAR_OF_CONSTRUCTION.fillna(0) > 1800).astype(int)
median_year = df_RE.loc[df_RE.HAS_YEAR == 1, "YEAR_OF_CONSTRUCTION"].median()
df_RE.loc[df_RE.HAS_YEAR == 0, "YEAR_OF_CONSTRUCTION"] = median_year

# Log-transform skewed variables
df_NR["LOG_LAND"] = np.log1p(df_NR.LAND_SIZE_SF)
df_NR = df_NR.drop(columns=["LAND_SIZE_SF"])
df_NR["LOG_VALUE"] = np.log1p(df_NR.ASSESSED_VALUE)

df_RE["LOG_LAND"] = np.log1p(df_RE.LAND_SIZE_SF)
df_RE = df_RE.drop(columns=["LAND_SIZE_SF"])
df_RE["LOG_VALUE"] = np.log1p(df_RE.ASSESSED_VALUE)

# One-hot enncode assesment class and property type
df_NR = pd.get_dummies(df_NR, columns=["ASSESSMENT_CLASS", "PROPERTY_TYPE"], dtype=np.float32)
df_RE = pd.get_dummies(df_RE, columns=["ASSESSMENT_CLASS", "PROPERTY_TYPE"], dtype=np.float32)

# Split into train test data
train_NR = df_NR.sample(frac=5/6, random_state=33)
test_NR = df_NR.drop(train_NR.index)

train_RE = df_RE.sample(frac=5/6, random_state=33)
test_RE = df_RE.drop(train_RE.index)

# Convert each unique community code to an integer and store in a dictionary
vocab_NR = {c: i + 1 for i, c in enumerate(sorted(train_NR["COMM_CODE"].unique()))}  # 0 = unseen

vocab_RE = {c: i + 1 for i, c in enumerate(sorted(train_RE["COMM_CODE"].unique()))}  # 0 = unseen

# Convert each row's community code to the integer from vocab dictionary, null values are 0
train_NR_c = train_NR["COMM_CODE"].map(vocab_NR).fillna(0).astype("int32").values
test_NR_c  = test_NR["COMM_CODE"].map(vocab_NR).fillna(0).astype("int32").values

train_RE_c = train_RE["COMM_CODE"].map(vocab_RE).fillna(0).astype("int32").values
test_RE_c  = test_RE["COMM_CODE"].map(vocab_RE).fillna(0).astype("int32").values

features_NR = [c for c in df_NR.columns if c not in ("ASSESSED_VALUE", "LOG_VALUE", "COMM_CODE")]

features_RE = [c for c in df_RE.columns if c not in ("ASSESSED_VALUE", "LOG_VALUE", "COMM_CODE")]

train_x_NR, test_x_NR = train_NR[features_NR], test_NR[features_NR]
train_y_NR, test_y_NR = train_NR["LOG_VALUE"], test_NR["LOG_VALUE"]

train_x_RE, test_x_RE = train_RE[features_RE], test_RE[features_RE]
train_y_RE, test_y_RE = train_RE["LOG_VALUE"], test_RE["LOG_VALUE"]

# Only normalize the continuous columns; leave dummies as 0/1
cont = ["YEAR_OF_CONSTRUCTION", "LAT", "LON", "LOG_LAND"]

mu_NR, sd_NR = train_x_NR[cont].mean(), train_x_NR[cont].std()
train_x_NR, test_x_NR = train_x_NR.copy(), test_x_NR.copy()
train_x_NR[cont] = (train_x_NR[cont] - mu_NR) / sd_NR
test_x_NR[cont] = (test_x_NR[cont] - mu_NR) / sd_NR

mu_RE, sd_RE = train_x_RE[cont].mean(), train_x_RE[cont].std()
train_x_RE, test_x_RE = train_x_RE.copy(), test_x_RE.copy()
train_x_RE[cont] = (train_x_RE[cont] - mu_RE) / sd_RE
test_x_RE[cont] = (test_x_RE[cont] - mu_RE) / sd_RE

# Num in recieves onne row of numeric features per house, comm in recives a single integer per house,
# representing community code
num_in_NR  = layers.Input(shape=(train_x_NR.shape[1],), name="num")
comm_in_NR = layers.Input(shape=(1,), dtype="int32", name="comm")

num_in_RE  = layers.Input(shape=(train_x_RE.shape[1],), name="num")
comm_in_RE = layers.Input(shape=(1,), dtype="int32", name="comm")

# Create lookup table, one row per community and 0 for unseen each row holds 8 learnable numbers
emb_NR = layers.Embedding(input_dim=len(vocab_NR) + 1, output_dim=8)(comm_in_NR)
emb_NR = layers.Flatten()(emb_NR)

emb_RE = layers.Embedding(input_dim=len(vocab_RE) + 1, output_dim=8)(comm_in_RE)
emb_RE = layers.Flatten()(emb_RE)

# Concatenate the numeric features with community code vector
x_NR = layers.Concatenate()([num_in_NR, emb_NR])
x_NR = layers.Dense(256, activation="relu")(x_NR)
x_NR = layers.Dense(128, activation="relu")(x_NR)
x_NR = layers.Dense(64, activation="relu")(x_NR)
out_NR = layers.Dense(1)(x_NR)

x_RE = layers.Concatenate()([num_in_RE, emb_RE])
x_RE = layers.Dense(256, activation="relu")(x_RE)
x_RE = layers.Dense(128, activation="relu")(x_RE)
x_RE = layers.Dense(64, activation="relu")(x_RE)
out_RE = layers.Dense(1)(x_RE)

model_NR = tf.keras.Model([num_in_NR, comm_in_NR], out_NR)

model_RE = tf.keras.Model([num_in_RE, comm_in_RE], out_RE)

model_NR.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
              loss='mae',
              metrics=['mse'])

w_NR = train_NR["ASSESSED_VALUE"].values
w_NR = w_NR ** 0.7                # soften: full weighting (power 1) can be unstable
w_NR = w_NR / w_NR.mean()             # normalize to mean 1


h_NR = model_NR.fit([train_x_NR.astype("float32"), train_NR_c], train_y_NR,
                    sample_weight=w_NR,
                    validation_split=0.2, epochs=100, batch_size=256,
                    callbacks=[
                        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-5),
                        tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True),
                    ])

# Evaluate in dollars
pred_NR = np.expm1(model_NR.predict([test_x_NR.astype("float32"), test_NR_c]).ravel())
true_NR = test_NR["ASSESSED_VALUE"].values
ape_NR = np.abs(pred_NR - true_NR) / true_NR
print("Median abs % error:", np.median(ape_NR))
print("MAE ($):", np.mean(np.abs(pred_NR - true_NR)))

# Baseline: predict the median
print("Baseline median abs % error Non-Residential:", np.median(np.abs(true_NR.mean() - true_NR) / true_NR))

model_RE.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
              loss='mse',
              metrics=['mae'])

h_RE = model_RE.fit([train_x_RE.astype("float32"),train_RE_c], train_y_RE,
              validation_split=0.2, epochs=30, batch_size=256,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

# Evaluate in dollars
pred_RE = np.expm1(model_RE.predict([test_x_RE.astype("float32"), test_RE_c]).ravel())
true_RE = test_RE["ASSESSED_VALUE"].values
ape_RE = np.abs(pred_RE - true_RE) / true_RE
print("Median abs % error:", np.median(ape_RE))
print("MAE ($):", np.mean(np.abs(pred_RE - true_RE)))

# Baseline: predict the median
print("Baseline median abs % error Residential:", np.median(np.abs(true_RE.mean() - true_RE) / true_RE))

# Absolute dollar errors for every test row in both models
abs_err_RE = np.abs(pred_RE - true_RE)
abs_err_NR = np.abs(pred_NR - true_NR)

n_RE, n_NR = len(abs_err_RE), len(abs_err_NR)

# Weighted average of the two MAEs (weights = number of test rows)
total_mae = (abs_err_RE.mean() * n_RE + abs_err_NR.mean() * n_NR) / (n_RE + n_NR)

# Same result, computed by pooling all errors
total_mae_pooled = np.concatenate([abs_err_RE, abs_err_NR]).mean()

print(f"Residential: n={n_RE}, MAE=${abs_err_RE.mean():,.0f}")
print(f"Non-residential: n={n_NR}, MAE=${abs_err_NR.mean():,.0f}")
print(f"COMBINED MAE ($): {total_mae:,.0f}  (pooled check: {total_mae_pooled:,.0f})")

# Combined median absolute % error across both groups
ape_all = np.concatenate([ape_RE, ape_NR])
print("COMBINED median abs % error:", np.median(ape_all))

print("RE share of total abs error:", abs_err_RE.sum() / (abs_err_RE.sum() + abs_err_NR.sum()))

for name, p, t in [("NR", pred_NR, true_NR), ("RE", pred_RE, true_RE)]:
    err = np.abs(p - t)
    top = np.sort(err)[::-1][:max(1, len(err)//100)]
    print(name, "MAE:", err.mean(), "| share of total error from top 1%:", top.sum()/err.sum())