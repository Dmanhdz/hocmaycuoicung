# Project Specification: Real-time Age and Gender Detection System with Temporal Consistency

## 1. Project Goal
Build a Python-based real-time face analysis system that detects Age and Gender.
**CRITICAL REQUIREMENT:** The project MUST implement and compare 4 specific model architectures to fulfill university grading criteria:
1.  **Neural Network (Dense/MLP)**
2.  **CNN (Convolutional Neural Network)**
3.  **LSTM (Long Short-Term Memory)**
4.  **GRU (Gated Recurrent Unit)**

## 2. Scientific Justification (Why use LSTM/GRU?)
To justify using RNNs (LSTM/GRU) for facial analysis, we treat the input not as single static images, but as a **sequence of frames** (video stream).
- **CNN:** Used for spatial feature extraction from a single frame.
- **LSTM/GRU:** Used to model temporal dependencies across multiple frames (e.g., smoothing prediction over 10 frames to prevent flickering).

## 3. Implementation Plan

### Step 1: Environment & Data
- Create `requirements.txt` with: `tensorflow`, `opencv-python`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`.
- Create `src/data_loader.py`:
    - Implement a function to simulate video sequences from a static dataset (like UTKFace) by applying slight augmentations to the same image 5-10 times to create a "fake video clip".
    - **Note:** Do not try to download massive datasets automatically. Create a dummy data generator first so I can plug in data later.

### Step 2: Model Architecture (`src/models.py`)
Create a class `FaceAnalysisModels` that builds 3 distinct pipelines:
-   **Shared Feature Extractor:** A small CNN (e.g., MobileNetV2 without top) to get a feature vector (e.g., shape 1280).
-   **Model A (Standard NN):** Input (Image) -> CNN Features -> Flatten -> Dense Layers -> Output.
-   **Model B (LSTM):** Input (Sequence of 10 Images) -> TimeDistributed(CNN) -> LSTM Layer -> Output.
-   **Model C (GRU):** Input (Sequence of 10 Images) -> TimeDistributed(CNN) -> GRU Layer -> Output.

### Step 3: Training & Custom Metrics (`train.py`)
-   Implement `train_model(model_type)` function.
-   **MANDATORY METRICS:** Since Keras lacks built-in multi-output F1-score, implement a custom callback or metric function to calculate and print:
    -   **Precision**
    -   **Recall**
    -   **F1-Score**
    (Calculated specifically for the Gender classification head).

### Step 4: Real-time Demo (`main.py`)
-   Use `cv2.VideoCapture(0)` to open webcam.
-   Detect faces using `cv2.CascadeClassifier`.
-   Maintain a buffer of the last 10 face frames.
-   **Interactive Mode:**
    -   Key '1': Switch to Standard NN (Instant prediction).
    -   Key '2': Switch to LSTM (Smoothed prediction).
    -   Key '3': Switch to GRU.
-   Display the current model name and metrics on the video feed.

## 4. Execution Command
Please generate the full project structure, all source code files, and the `requirements.txt` based on this specification.