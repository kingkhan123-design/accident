import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix
import pickle
import os

# Define file paths
csv_path = r"C:\Users\VyankateshPandit\Desktop\Sakshi\synthetic_accident_data_final_80_90_with_nulls_v2.csv"
model_save_path = r"C:\Users\VyankateshPandit\Desktop\Sakshi\model_pipeline.pkl"

print("Loading data...")
if not os.path.exists(csv_path):
    print(f"Error: CSV file not found at {csv_path}")
    exit()

a = pd.read_csv(csv_path)

# Data Cleaning (replicating notebook logic)
print("Cleaning data...")
# Dropping duplicates
a.drop_duplicates(inplace=True) # Note: notebook used a = a.drop_duplicates() but showed output.

# Fill NAs
# Note: Using recommended pandas methods to avoid FutureWarnings if possible, 
# but sticking close to notebook logic for consistency.
a['num_objects'] = a['num_objects'].fillna(a['num_objects'].mean()).astype(int)
a['num_car'] = a['num_car'].fillna(a['num_car'].mean()).astype(int)
a['hour'] = a['hour'].fillna(a['hour'].mean()).astype(int)

# Mode returns a Series, take [0]
if not a['weather'].mode().empty:
    a['weather'] = a['weather'].fillna(a['weather'].mode()[0])
if not a['road'].mode().empty:
    a['road'] = a['road'].fillna(a['road'].mode()[0])
    
a['speed'] = a['speed'].fillna(a['speed'].median())
a['closest_dist'] = a['closest_dist'].fillna(a['closest_dist'].median())
a['accident'] = a['accident'].fillna(0).astype(int)

# Drop num_ped as in notebook
if 'num_ped' in a.columns:
    a.drop(columns=['num_ped'], inplace=True, axis=1)

# Label Encoding
print("Encoding data...")
le_weather = LabelEncoder()
le_accident = LabelEncoder()
le_road = LabelEncoder()

# Fit transform only handles non-nulls usually, but we filled nulls above.
# Convert to string just in case mixed types caused issues, though fillna handling should suffice.
a['weather'] = le_weather.fit_transform(a['weather'].astype(str))
a['accident'] = le_accident.fit_transform(a['accident'])
a['road'] = le_road.fit_transform(a['road'].astype(str))

# Prepare X and y
x = a.drop(labels=['accident'], axis=1)
y = a['accident']

# Split
print("Splitting data...")
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.30, random_state=42)

# Create Pipeline
# requested: "add pipeline for scaler and svc"
print("Training Pipeline (StandardScaler + SVC)...")
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svc', SVC())
])

# Train
pipeline.fit(x_train, y_train)

# Predict
y_train_pred = pipeline.predict(x_train)
y_test_pred = pipeline.predict(x_test)

# Evaluate
train_acc = accuracy_score(y_train, y_train_pred)
train_c = confusion_matrix(y_train, y_train_pred)

test_acc = accuracy_score(y_test, y_test_pred)
test_c = confusion_matrix(y_test, y_test_pred)

print("\n--- Results ---")
print(f"Training Accuracy: {train_acc}")
print("Training Confusion Matrix:")
print(train_c)

print(f"Testing Accuracy: {test_acc}")
print("Testing Confusion Matrix:")
print(test_c)

# Save model
print(f"\nSaving pipeline to {model_save_path}...")
with open(model_save_path, "wb") as f:
    pickle.dump(pipeline, f)
print("Done.")
