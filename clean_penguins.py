import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler

# Load dataset directly from seaborn and save a raw copy if you want it in your repo
raw_df = sns.load_dataset("penguins")
raw_df.to_csv("penguins_raw.csv", index=False)

print("Initial shape:", raw_df.shape)
print("\nNull counts:\n", raw_df.isna().sum())
print("\nColumn types:\n", raw_df.dtypes)

df = raw_df.copy()

# Impute missing numeric measurements with median and missing sex with mode
numeric_cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

df["sex"] = df["sex"].fillna(df["sex"].mode()[0])

# Encode categorical columns: label-style map for target 'species', one-hot for 'island' and 'sex'
species_map = {"Adelie": 0, "Chinstrap": 1, "Gentoo": 2}
df["species"] = df["species"].map(species_map)
df = pd.get_dummies(df, columns=["island", "sex"], drop_first=True, dtype=int)

# Detect outliers on body_mass_g via IQR and save boxplot comparison
q25 = df["body_mass_g"].quantile(0.25)
q75 = df["body_mass_g"].quantile(0.75)
iqr_val = q75 - q25
low_cut = q25 - 1.5 * iqr_val
high_cut = q75 + 1.5 * iqr_val

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
sns.boxplot(x=df["body_mass_g"], ax=ax1, color="#2b8cbe")
ax1.set_title("Body Mass (g) - Raw")

cleaned = df[(df["body_mass_g"] >= low_cut) & (df["body_mass_g"] <= high_cut)].copy()

sns.boxplot(x=cleaned["body_mass_g"], ax=ax2, color="#7bccc4")
ax2.set_title("Body Mass (g) - Outliers Removed")

plt.tight_layout()
plt.savefig("body_mass_outliers.png", dpi=150)
plt.close()

print(f"\nRows before outlier removal: {len(df)} | After: {len(cleaned)}")

# Normalize numeric features to [0, 1] using MinMaxScaler
scaler = MinMaxScaler()
cleaned[numeric_cols] = scaler.fit_transform(cleaned[numeric_cols])

cleaned.to_csv("penguins_preprocessed.csv", index=False)
print("\nSaved penguins_raw.csv, penguins_preprocessed.csv, and body_mass_outliers.png")