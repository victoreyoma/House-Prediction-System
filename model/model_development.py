# /model/model_development.py

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load Dataset
# Ensure train.csv is in the same directory or provide the correct path
try:
    df = pd.read_csv('model/train.csv')
except FileNotFoundError:
    print("Error: train.csv not found. Please download it from Kaggle and place it in the /model/ folder.")
    exit()

# 2. Feature Selection
# We are choosing 6 features + the target variable 'SalePrice'
selected_features = ['OverallQual', 'GrLivArea', 'TotalBsmtSF', 'GarageCars', 'FullBath', 'YearBuilt']
target = 'SalePrice'

# Filter dataset
df = df[selected_features + [target]]

# 3. Data Preprocessing
# a. Handling missing values (Fill with median)
df.fillna(df.median(), inplace=True)

# b. Encoding (Not applicable as we selected only numerical features)
# c. Scaling (Random Forest is insensitive to scaling, so skipping this step is fine)

# Split Data
X = df[selected_features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Implement Algorithm: Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate Model
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"Model Performance:\nMAE: {mae:.2f}\nMSE: {mse:.2f}\nRMSE: {rmse:.2f}\nR² Score: {r2:.4f}")

# 6. Save the trained model
with open('house_price_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\nModel saved successfully as 'house_price_model.pkl'")