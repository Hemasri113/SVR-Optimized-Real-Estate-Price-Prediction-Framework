# -------------------------
# 1️⃣ Import Libraries
# -------------------------
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from sklearn.preprocessing import OneHotEncoder
import pickle

# -------------------------
# 2️⃣ Load Dataset
# -------------------------
df = pd.read_csv("House Price.csv.csv")   # <-- YOUR FILE

# -------------------------
# 3️⃣ Handle Categorical Column: CITY
# -------------------------
# One-hot encode 'city'
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
city_encoded = ohe.fit_transform(df[['city']])

# Convert OHE output to DataFrame
city_df = pd.DataFrame(city_encoded, columns=ohe.get_feature_names_out(['city']))

# -------------------------
# 4️⃣ Combine Encoded City With Numeric Features
# -------------------------
# Drop unused columns
df_numeric = df.drop(['statezip', 'street', 'country'], axis=1)

# Add area feature
df_numeric['area'] = df_numeric['sqft_living'] + df_numeric['sqft_lot']

# Combine numeric + city OHE columns
df_final = pd.concat([df_numeric.drop('city', axis=1), city_df], axis=1)

# -------------------------
# 5️⃣ Select Features
# -------------------------
selected_features = ['sqft_living', 'sqft_lot', 'floors', 'bedrooms', 'bathrooms', 'area']
selected_features += list(city_df.columns)  # <-- Add encoded city columns

X = df_final[selected_features]
y = df_final['price']

# -------------------------
# 6️⃣ Train-Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# 7️⃣ Feature Scaling
# -------------------------
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------
# 8️⃣ Train the SVR Model
# -------------------------
svm_regressor = SVR(kernel='linear')
svm_regressor.fit(X_train_scaled, y_train)

print("Model training completed with CITY feature!")

# -------------------------
# 9️⃣ Save Model + Scaler + OHE
# -------------------------
pickle.dump(svm_regressor, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(ohe, open("city_encoder.pkl", "wb"))

print("model.pkl, scaler.pkl, city_encoder.pkl saved successfully!")
