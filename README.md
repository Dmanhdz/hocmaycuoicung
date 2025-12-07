# Real-time Age and Gender Detection System

This project implements a real-time face analysis system that detects age and gender using different deep learning architectures. The system is designed to work with a webcam feed and provides a comparison between different model architectures.

## Features

- Real-time face detection and analysis
- Multiple model architectures:
  - MLP (Multi-Layer Perceptron)
  - LSTM (Long Short-Term Memory)
  - GRU (Gated Recurrent Unit)
- Temporal consistency using sequence processing (for LSTM/GRU)
- Interactive demo with model switching
- Performance metrics including F1-score, precision, and recall

## Project Structure

```
project/
├── src/
│   ├── __init__.py
│   ├── data_loader.py    # Data loading and preprocessing
│   ├── models.py         # Model architectures
│   ├── train.py          # Training script
│   └── main.py           # Real-time demo
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd HocMayNangCao
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training the Models

To train a specific model, use the following command:

```bash
python -m src.train --model [mlp|lstm|gru] --epochs 50 --batch_size 32
```

Example:
```bash
python -m src.train --model lstm --epochs 50 --batch_size 32
```

### Running the Real-time Demo

To run the real-time demo with a trained model:

```bash
python -m src.main --model models/[model_name]_best_model.h5
```

Example:
```bash
python -m src.main --model models/lstm_best_model.h5
```

### Interactive Controls

- Press `1`: Switch to MLP model
- Press `2`: Switch to LSTM model
- Press `3`: Switch to GRU model
- Press `q`: Quit the application

## Model Architectures

1. **MLP (Multi-Layer Perceptron)**
   - Simple feedforward neural network
   - Processes single frames independently
   - Fast inference but no temporal consistency

2. **LSTM (Long Short-Term Memory)**
   - Processes sequences of frames
   - Captures temporal dependencies
   - Better for handling video data

3. **GRU (Gated Recurrent Unit)**
   - Similar to LSTM but with fewer parameters
   - Faster training with comparable performance to LSTM
   - Good balance between speed and accuracy

## Performance Metrics

The models are evaluated using the following metrics:
- **Gender Classification**: Accuracy, Precision, Recall, F1-Score
- **Age Prediction**: Mean Absolute Error (MAE)

## Notes

- The project includes a dummy data generator for testing purposes.
- For real-world use, you should train the models on a proper dataset like UTKFace or IMDB-WIKI.
- The models use transfer learning with MobileNetV2 as the feature extractor.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
