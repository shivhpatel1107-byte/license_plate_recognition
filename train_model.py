# Train Character CNN Model for License Plate Recognition

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
import os

def create_training_data():
    """Create sample training data for characters."""
    
    print("🔨 Creating training data...")
    
    characters = []
    labels = []
    
    # 0-9 (digits)
    for i in range(10):
        char = str(i)
        # Create sample character image (you should replace with real data)
        img = np.zeros((20, 20), dtype=np.uint8)
        cv2.putText(img, char, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 
                   1.0, 255, thickness=2)
        characters.append(img)
        labels.append(i)
    
    # A-Z (letters)
    for i in range(26):
        char = chr(ord('A') + i)
        img = np.zeros((20, 20), dtype=np.uint8)
        cv2.putText(img, char, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 
                   1.0, 255, thickness=2)
        characters.append(img)
        labels.append(i + 10)
    
    return characters, labels

def train_model():
    """Train the character recognition CNN model."""
    
    print("\n" + "=" * 70)
    print("🎓 Training Character Recognition CNN Model")
    print("=" * 70)
    
    # Create training data
    characters, labels = create_training_data()
    
    # Convert to numpy arrays
    X = np.array(characters)
    y = np.array(labels)
    
    # Normalize
    X = X / 255.0
    
    # Add channel dimension
    X = np.expand_dims(X, axis=-1)
    
    print(f"✅ Training data created: {len(X)} samples")
    
    # Create model
    model = keras.Sequential([
        layers.Input(shape=(20, 20, 1)),
        
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(36, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("✅ Model created!")
    print(model.summary())
    
    # Train model
    print("\n🎯 Training model...")
    
    history = model.fit(
        X, y,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    print("\n✅ Training completed!")
    
    # Save model
    model_path = "models/character_cnn.h5"
    
    if not os.path.exists("models"):
        os.makedirs("models")
    
    model.save(model_path)
    
    print(f"✅ Model saved to {model_path}")
    
    return history

if __name__ == "__main__":
    train_model()