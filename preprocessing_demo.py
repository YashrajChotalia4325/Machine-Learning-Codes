import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler

# Step 1: Load dataset
df = pd.read_csv("Telecom_Churn_Analysis.csv")

# Display first few rows
print("Original Dataset:")
print(df.head())

df.loc[3:5, 'tenure'] = np.nan   # make some missing values in numeric column
df.loc[10:12, 'gender'] = np.nan  # make some missing in categorical column

print("\nAfter introducing missing values:")
print(df.isnull().sum())

# For numerical columns → Mean or Median Imputation
num_imputer = SimpleImputer(strategy='mean')
df['tenure'] = num_imputer.fit_transform(df[['tenure']])

# For categorical columns → Mode Imputation (most frequent)
cat_imputer = SimpleImputer(strategy='most_frequent')
df['gender'] = cat_imputer.fit_transform(df[['gender']])

print("\nAfter handling missing values:")
print(df.isnull().sum())

import pandas as pd
from sklearn.impute import SimpleImputer

# Example dataset
df = pd.DataFrame({
    'gender': ['Male', 'Female', None, 'Male', None]
})

print("Before Imputation:\n", df)

# Imputer
cat_imputer = SimpleImputer(strategy='most_frequent')
df['gender'] = cat_imputer.fit_transform(df['gender'].values.reshape(-1, 1)).ravel()

print("\nAfter Imputation:\n", df)

# One-Hot Encode multi-class categorical column
df = pd.get_dummies(df, columns=['InternetService', 'Contract'], drop_first=True)

print("\nAfter Encoding:")
print(df.head())

# Select numeric columns for scaling
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

# Standardization
scaler_standard = StandardScaler()
standard_scaled = scaler_standard.fit_transform(df[numeric_cols])
df_standard = pd.DataFrame(standard_scaled, columns=[col + '_std' for col in numeric_cols])

# Normalization
scaler_minmax = MinMaxScaler()
minmax_scaled = scaler_minmax.fit_transform(df[numeric_cols])
df_minmax = pd.DataFrame(minmax_scaled, columns=[col + '_minmax' for col in numeric_cols])

# Combine scaled results for comparison
scaled_df = pd.concat([df[numeric_cols].head(), df_standard.head(), df_minmax.head()], axis=1)

print("\nComparison of Scaling:")
print(scaled_df)