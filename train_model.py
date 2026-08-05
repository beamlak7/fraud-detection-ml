import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import warnings

warnings.filterwarnings('ignore')

print("1. Loading dataset...")
# Load the dataset we downloaded and renamed
df = pd.read_csv('fraud_data.csv')

print(f"Dataset shape: {df.shape}")
print("Checking target distribution ('isFraud'):")
print(df['isFraud'].value_counts())

# Drop columns that won't help the model generalize
# ('step' is time-based, nameOrig/nameDest are unique customer IDs, isFlaggedFraud is a basic legacy rule)
df_model = df.drop(columns=['step', 'nameOrig', 'nameDest', 'isFlaggedFraud'])

# Separate input features (X) from the target label (y)
X = df_model.drop(columns=['isFraud'])
y = df_model['isFraud']

# Split data: 70% for training, 30% for evaluating accuracy
print("2. Splitting data into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Define numeric and categorical feature names
numeric_features = ['amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
categorical_features = ['type']

# Build the preprocessor (scales numbers, converts text categories to numbers)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first'), categorical_features)
    ]
)

# Build the complete ML pipeline
# We set class_weight='balanced' because fraud is rare (<1% of data)
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000))
])

print("3. Training the Logistic Regression model (this may take a minute)...")
pipeline.fit(X_train, y_train)

print("4. Evaluating model performance...")
y_pred = pipeline.predict(X_test)

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

# Save the trained pipeline to disk
model_filename = 'fraud_detection_pipeline.pkl'
joblib.dump(pipeline, model_filename)
print(f"\n5. Success! Model saved as '{model_filename}'")