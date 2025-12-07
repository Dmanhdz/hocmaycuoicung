import cv2
import numpy as np
import time
from collections import deque
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

class RealTimeDetector:
    def __init__(self, model_path=None, input_shape=(224, 224, 3), sequence_length=10):
        """
        Initialize the real-time detector
        
        Args:
            model_path: Path to the trained model
            input_shape: Shape of input images
            sequence_length: Number of frames in sequence (for LSTM/GRU)
        """
        self.input_shape = input_shape
        self.sequence_length = sequence_length
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.frame_buffer = deque(maxlen=sequence_length)
        self.model = None  # Initialize model as None
        self.current_model = None
        self.model_type = None
        self.model_path = model_path
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        self.model = None 
        
        # Load the model if path is provided
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load a pre-trained model"""
        try:
            self.model = load_model(model_path, compile=False)
            self.model_type = self._detect_model_type()
            print(f"Loaded {self.model_type.upper()} model from {model_path}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def _detect_model_type(self):
        """Detect the type of the loaded model"""
        model_layers = [layer.name.lower() for layer in self.model.layers]
        
        if any('lstm' in layer for layer in model_layers):
            return 'lstm'
        elif any('gru' in layer for layer in model_layers):
            return 'gru'
        else:
            return 'mlp'
    
    def preprocess_face(self, face_img):
        """Preprocess face image for the model"""
        # Resize to model input size
        face_img = cv2.resize(face_img, (self.input_shape[0], self.input_shape[1]))
        # Convert to RGB and preprocess for MobileNetV2
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_img = preprocess_input(face_img)
        return face_img
    
    def predict(self, frame):
        """Predict age and gender from a frame"""
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        # Process each detected face
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi = frame[y:y+h, x:x+w]
            
            # Preprocess face
            processed_face = self.preprocess_face(face_roi)
            
            # Add to frame buffer
            self.frame_buffer.append(processed_face)
            
            # Skip if not enough frames for sequence models
            if self.model_type in ['lstm', 'gru'] and len(self.frame_buffer) < self.sequence_length:
                continue
            
            # Make prediction
            if self.model:
                if self.model_type == 'mlp':
                    # Use the most recent face for MLP
                    input_data = np.expand_dims(self.frame_buffer[-1], axis=0)
                else:
                    # Use sequence for LSTM/GRU
                    input_data = np.array(self.frame_buffer)[-self.sequence_length:]
                    input_data = np.expand_dims(input_data, axis=0)
                
                # Predict
                predictions = self.model.predict(input_data)
                
                # Get predictions
                if isinstance(predictions, list):
                    gender_pred = predictions[0][0][0]
                    age_pred = predictions[1][0][0]
                else:
                    # Handle single output models (if any)
                    gender_pred = predictions[0][0]
                    age_pred = predictions[0][1]
                
                # Process predictions
                gender = 'Male' if gender_pred > 0.5 else 'Female'
                gender_confidence = max(gender_pred, 1 - gender_pred)
                age = int(age_pred)
                
                # Draw bounding box and predictions
                self._draw_predictions(frame, x, y, w, h, gender, gender_confidence, age)
        
        return frame
    
    def _draw_predictions(self, frame, x, y, w, h, gender, gender_confidence, age):
        """Draw predictions on the frame"""
        # Draw rectangle around face
        color = (0, 255, 0)  # Green
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        
        # Prepare text
        gender_text = f"{gender} ({gender_confidence*100:.1f}%)"
        age_text = f"Age: {age}"
        model_text = f"Model: {self.model_type.upper()}"
        fps_text = f"FPS: {self.fps:.1f}"
        
        # Draw text background
        cv2.rectangle(frame, (x, y-100), (x+200, y), (0, 0, 0), -1)
        
        # Draw text
        cv2.putText(frame, gender_text, (x+5, y-70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, age_text, (x+5, y-40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, model_text, (x+5, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw FPS in top-right corner
        cv2.putText(frame, fps_text, (frame.shape[1]-120, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    def update_fps(self):
        """Calculate and update FPS"""
        self.frame_count += 1
        
        # Calculate FPS every second
        current_time = time.time()
        elapsed = current_time - self.start_time
        
        if elapsed > 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.start_time = current_time

def main():
    import argparse
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Real-time age and gender detection')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to the trained model file')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera device index (default: 0)')
    
    args = parser.parse_args()
    
    # Initialize the detector
    detector = RealTimeDetector(model_path=args.model)
    
    # Open the camera
    cap = cv2.VideoCapture(args.camera)
    
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return
    
    print("Starting real-time detection. Press 'q' to quit.")
    print("Press '1' for MLP, '2' for LSTM, '3' for GRU")
    
    try:
        while True:
            # Read frame from camera
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame.")
                break
            
            # Process frame
            output_frame = detector.predict(frame)
            
            # Update FPS
            detector.update_fps()
            
            # Display the frame
            cv2.imshow('Age and Gender Detection', output_frame)
            
            # Check for key presses
            key = cv2.waitKey(1) & 0xFF
            
            # Exit on 'q' key
            if key == ord('q'):
                break
            
            # Model selection
            elif key == ord('1'):
                detector.load_model('models/mlp_best_model.h5')
            elif key == ord('2'):
                detector.load_model('models/lstm_best_model.h5')
            elif key == ord('3'):
                detector.load_model('models/gru_best_model.h5')
    
    except KeyboardInterrupt:
        print("\nStopping detection...")
    
    finally:
        # Release resources
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
