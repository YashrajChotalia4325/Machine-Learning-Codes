# Step 1: Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Step 2: Load Dataset
df = pd.read_csv("Telecom_Churn_Analysis.csv")

# Step 3: Clean Data
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Step 4: Encode Categorical Columns
label = LabelEncoder()
for col in df.select_dtypes('object').columns:
    df[col] = label.fit_transform(df[col])

# Step 5: Split features and target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Step 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Step 7: Min-Max Scaling
minmax = MinMaxScaler()
X_train_min = minmax.fit_transform(X_train)
X_test_min = minmax.transform(X_test)

# Step 8: Standard Scaling
standard = StandardScaler()
X_train_std = standard.fit_transform(X_train)
X_test_std = standard.transform(X_test)

# Step 9: Logistic Regression (MinMax)
model_min = LogisticRegression(max_iter=1000)
model_min.fit(X_train_min, y_train)
y_pred_min = model_min.predict(X_test_min)
acc_min = accuracy_score(y_test, y_pred_min)

# Step 10: Logistic Regression (StandardScaler)
model_std = LogisticRegression(max_iter=1000)
model_std.fit(X_train_std, y_train)
y_pred_std = model_std.predict(X_test_std)
acc_std = accuracy_score(y_test, y_pred_std)

# Step 11: Compare Results
print(f"MinMaxScaler Accuracy: {acc_min:.4f}")
print(f"StandardScaler Accuracy: {acc_std:.4f}")
