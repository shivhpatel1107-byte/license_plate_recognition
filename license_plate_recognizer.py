# License Plate Recognition System
# Real-time license plate recognition using OpenCV and Deep Learning

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import os

class LicensePlateRecognizer:
    """License Plate Recognition System using Computer Vision and Deep Learning."""
    
    def __init__(self):
        """Initialize the recognizer."""
        print("🚗 Initializing License Plate Recognition System...")
        
        # Initialize OpenCV
        self.cap = None
        
        # Load or create character recognition model
        self.model = self.load_or_create_model()
        
        print("✅ License Plate Recognition System Ready!")
    
    def load_or_create_model(self):
        """Load existing model or create a new CNN model."""
        model_path = "models/character_cnn.h5"
        
        # Try to load existing model
        if os.path.exists(model_path):
            try:
                model = keras.models.load_model(model_path)
                print(f"✅ Loaded existing model from {model_path}")
                return model
            except Exception as e:
                print(f"⚠️ Could not load model: {e}")
        
        # Create new CNN model for character recognition
        print("🔨 Creating new CNN model for character recognition...")
        model = self.create_character_cnn_model()
        
        return model
    
    def create_character_cnn_model(self):
        """Create CNN model for character recognition."""
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=(20, 20, 1)),
            
            # Convolutional layers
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
            
            # Fully connected layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(36, activation='softmax')  # 26 letters + 10 digits
        ])
        
        # Compile model
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ CNN Model Created!")
        return model
    
    def detect_license_plate(self, image):
        """Detect license plate in image using OpenCV."""
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Use edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        license_plate_rect = None
        
        # Look for license plate contour
        for contour in contours:
            # Get contour properties
            area = cv2.contourArea(contour)
            
            # Filter by area (typical license plate size)
            if 1000 < area < 50000:
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                
                # Check aspect ratio (license plates are typically wide)
                aspect_ratio = w / float(h)
                
                # License plates typically have aspect ratio 2-5
                if 2 < aspect_ratio < 5:
                    license_plate_rect = (x, y, w, h)
                    break
        
        return license_plate_rect
    
    def preprocess_image(self, image):
        """Preprocess image for character recognition."""
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply thresholding
        _, thresh = cv2.threshold(gray, 0, 255, 
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Resize to standard size
        resized = cv2.resize(thresh, (20, 20))
        
        # Normalize
        normalized = resized / 255.0
        
        # Add channel dimension
        normalized = np.expand_dims(normalized, axis=0)
        
        return normalized
    
    def segment_characters(self, plate_image):
        """Segment individual characters from license plate image."""
        
        # Convert to grayscale
        gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        
        # Apply thresholding
        _, thresh = cv2.threshold(gray, 0, 255, 
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, 
                                     cv2.CHAIN_APPROX_SIMPLE)
        
        characters = []
        
        # Extract each character
        for contour in contours:
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter by size (remove noise)
            if w > 5 and h > 5:
                # Extract character
                char_image = plate_image[y:y+h, x:x+w]
                
                # Preprocess character
                char_processed = self.preprocess_image(char_image)
                
                characters.append(char_processed)
        
        return characters
    
    def recognize_character(self, char_image):
        """Recognize a single character using CNN model."""
        
        # Predict character
        prediction = self.model.predict(char_image)
        
        # Get character index
        char_index = np.argmax(prediction)
        
        # Convert to character
        if char_index < 10:
            # Digit (0-9)
            character = str(char_index)
        else:
            # Letter (A-Z)
            character = chr(char_index - 10 + ord('A'))
        
        return character
    
    def recognize_license_plate(self, image):
        """Full license plate recognition pipeline."""
        
        print("\n🔍 Detecting license plate...")
        
        # Step 1: Detect license plate
        plate_rect = self.detect_license_plate(image)
        
        if plate_rect is None:
            print("❌ No license plate detected!")
            return None
        
        # Extract license plate region
        x, y, w, h = plate_rect
        plate_image = image[y:y+h, x:x+w]
        
        print(f"✅ License plate detected at position: ({x}, {y})")
        print(f"   Size: {w}x{h}")
        
        # Step 2: Segment characters
        print("🔍 Segmenting characters...")
        characters = self.segment_characters(plate_image)
        
        if len(characters) == 0:
            print("❌ No characters found!")
            return None
        
        print(f"✅ Found {len(characters)} characters")
        
        # Step 3: Recognize each character
        print("🔍 Recognizing characters...")
        plate_text = ""
        
        for i, char_image in enumerate(characters):
            character = self.recognize_character(char_image)
            plate_text += character
            print(f"   Character {i+1}: {character}")
        
        print(f"\n🚗 License Plate Number: {plate_text}")
        
        return plate_text
    
    def process_image(self, image_path):
        """Process a single image file."""
        
        print(f"\n📷 Processing image: {image_path}")
        
        # Load image
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"❌ Could not load image: {image_path}")
            return None
        
        # Recognize license plate
        plate_number = self.recognize_license_plate(image)
        
        return plate_number
    
    def process_video(self):
        """Process video stream (real-time)."""
        
        print("\n🎥 Starting real-time video processing...")
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            print("❌ Could not open camera!")
            return
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("✅ Camera opened. Press 'q' to quit...")
        
        while True:
            # Read frame
            ret, frame = self.cap.read()
            
            if not ret:
                print("❌ Could not read frame!")
                continue
            
            # Display frame info
            cv2.putText(frame, "Press 'q' to quit", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Detect license plate
            plate_rect = self.detect_license_plate(frame)
            
            if plate_rect is not None:
                # Draw rectangle on license plate
                x, y, w, h = plate_rect
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Recognize plate
                plate_number = self.recognize_license_plate(frame)
                
                if plate_number:
                    # Display plate number
                    cv2.putText(frame, f"Plate: {plate_number}", 
                               (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.7, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow("License Plate Recognition", frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Close camera
        self.cap.release()
        cv2.destroyAllWindows()
        
        print("✅ Video processing stopped.")
    
    def save_model(self):
        """Save trained model."""
        
        model_path = "models/character_cnn.h5"
        
        # Create models directory if it doesn't exist
        if not os.path.exists("models"):
            os.makedirs("models")
        
        # Save model
        self.model.save(model_path)
        
        print(f"✅ Model saved to {model_path}")


def main():
    """Main program entry."""
    
    print("\n" + "=" * 70)
    print("🚗 LICENSE PLATE RECOGNITION SYSTEM")
    print("=" * 70)
    print("Advanced Computer Vision & Deep Learning Project")
    print("=" * 70)
    
    # Initialize recognizer
    recognizer = LicensePlateRecognizer()
    
    print("\nOptions:")
    print("1. Process image file")
    print("2. Real-time video processing")
    print("3. Exit")
    print("=" * 70)
    
    choice = input("Enter your choice: ").strip()
    
    if choice == "1":
        # Process image
        image_path = input("Enter image path: ").strip()
        
        if image_path:
            plate_number = recognizer.process_image(image_path)
            
            if plate_number:
                print(f"\n🎉 License Plate: {plate_number}")
            else:
                print("\n❌ Could not recognize license plate.")
        
        # Save model
        recognizer.save_model()
        
    elif choice == "2":
        # Real-time processing
        recognizer.process_video()
        
    elif choice == "3":
        print("\n👋 Exiting License Plate Recognition System...")
        print("Thanks for using!")
        
    else:
        print("\n❌ Invalid choice!")


if __name__ == "__main__":
    main()