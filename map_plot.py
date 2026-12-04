import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("yyc_pv.csv")
df = data[["ASSESSMENT_CLASS", "LAT", "LON", "ASSESSED_VALUE"]].dropna()
df = df[df.ASSESSED_VALUE > 0]

# Optional: residential only, so farmland and commercial don't wash out the colours
df = df[df.ASSESSMENT_CLASS == "RE"]

# Use the log of the value so a few expensive properties don't dominate the colour scale
df["LOG_VALUE"] = np.log10(df.ASSESSED_VALUE)

# Clip the colour range to the 2nd-98th percentile so outliers don't flatten the colours
vmin, vmax = df.LOG_VALUE.quantile([0.10, 0.98])

fig, ax = plt.subplots(figsize=(10, 10))
sc = ax.scatter(df.LON, df.LAT, c=df.LOG_VALUE, s=1, cmap="viridis",
                vmin=vmin, vmax=vmax, linewidths=0, rasterized=True)

# Correct the stretching: a degree of longitude is shorter than a degree of latitude at this latitude
ax.set_aspect(1 / np.cos(np.radians(df.LAT.mean())))

cbar = fig.colorbar(sc, ax=ax, shrink=0.8)
cbar.set_label("Assessed value ($)")
ticks = cbar.get_ticks()
cbar.set_ticks(ticks)
cbar.set_ticklabels([f"${10**t:,.0f}" for t in ticks])

ax.set_title("Calgary property assessed values")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
plt.tight_layout()
plt.show()