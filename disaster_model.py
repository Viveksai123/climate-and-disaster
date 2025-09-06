import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras import layers, models
import joblib
import sys

def main():
    print("Starting disaster severity prediction model script...")

    # Load dataset
    try:
        data = pd.read_csv('data.csv')
    except FileNotFoundError:
        print("Error: 'data.csv' file not found in current directory.")
        sys.exit(1)

    print(f"Loaded dataset with shape: {data.shape}")

    # Convert timestamp to datetime and extract features
    data['timestamp'] = pd.to_datetime(data['timestamp'])
    data['hour'] = data['timestamp'].dt.hour
    data['day'] = data['timestamp'].dt.day
    data['month'] = data['timestamp'].dt.month
    data.drop(columns=['timestamp'], inplace=True)
    print("Extracted datetime features (hour, day, month).")

    # Categorical columns to encode
    categorical_cols = [
        'building_damage_level',
        'road_condition',
        'infrastructure_status',
        'affected_area_type',
        'immediate_action_required'
    ]

    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        label_encoders[col] = le
    print("Encoded categorical features.")

    # Encode target variable: disaster_severity_level
    target_col = 'disaster_severity_level'
    target_le = LabelEncoder()
    data[target_col] = target_le.fit_transform(data[target_col])
    print(f"Encoded target column '{target_col}' with classes: {list(target_le.classes_)}")

    # Features and labels
    X = data.drop(columns=[target_col, 'survivor_presence_likelihood'])
    y = data[target_col]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Split data: train shape {X_train.shape}, test shape {X_test.shape}")

    # Feature scaling for numeric columns
    numeric_cols = X.select_dtypes(include=['float64', 'int64']).columns
    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
    print("Scaled numeric features.")

    # Define the TensorFlow model
    model = models.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(len(target_le.classes_), activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    print("Starting model training...")
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=30,
        batch_size=32,
        verbose=2
    )
    print("Training completed.")

    # Evaluate the model
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
    print(f"Test Accuracy: {test_acc:.4f}")

    # Save the model and scalers
    model.save("disaster_severity_model.h5")
    joblib.dump(scaler, "feature_scaler.save")
    joblib.dump(label_encoders, "label_encoders.save")
    joblib.dump(target_le, "target_label_encoder.save")
    print("Saved model and encoders/scalers.")

if __name__ == "__main__":
    main()
