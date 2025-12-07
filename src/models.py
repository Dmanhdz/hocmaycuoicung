import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Input, Dense, Flatten, LSTM, GRU, TimeDistributed, 
    Dropout, BatchNormalization, GlobalAveragePooling2D, Concatenate
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import MeanAbsoluteError, BinaryAccuracy, Precision, Recall
from tensorflow.keras.losses import BinaryCrossentropy, MeanAbsoluteError as MAE

class FaceAnalysisModels:
    def __init__(self, input_shape=(224, 224, 3), sequence_length=10):
        self.input_shape = input_shape
        self.sequence_length = sequence_length
        self.feature_extractor = self._build_feature_extractor()
        
    def _build_feature_extractor(self):
        """Build the shared feature extractor (CNN)"""
        base_model = MobileNetV2(
            input_shape=self.input_shape,
            include_top=False,
            weights='imagenet',
            pooling='avg'
        )
        
        # Freeze the base model layers
        base_model.trainable = False
        
        return base_model
    
    def build_mlp_model(self):
        """Build a standard MLP model"""
        # Input layer
        inputs = Input(shape=self.input_shape, name='image_input')
        
        # Extract features
        features = self.feature_extractor(inputs)
        
        # Dense layers
        x = Dense(512, activation='relu')(features)
        x = Dropout(0.5)(x)
        x = BatchNormalization()(x)
        
        # Gender output (binary classification)
        gender_output = Dense(1, activation='sigmoid', name='gender_output')(x)
        
        # Age output (regression)
        age_output = Dense(1, activation='relu', name='age_output')(x)
        
        # Create model
        model = Model(
            inputs=inputs,
            outputs=[gender_output, age_output],
            name='mlp_model'
        )
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss={
                'gender_output': BinaryCrossentropy(),
                'age_output': MAE()
            },
            metrics={
                'gender_output': [
                    'accuracy',
                    Precision(name='precision'),
                    Recall(name='recall'),
                    self.f1_score
                ],
                'age_output': ['mae']
            }
        )
        
        return model
    
    def build_lstm_model(self):
        """Build an LSTM model for sequence processing"""
        # Input layer for sequences
        sequence_input = Input(shape=(self.sequence_length,) + self.input_shape, name='sequence_input')
        
        # Process each frame through the feature extractor
        processed_sequence = TimeDistributed(self.feature_extractor)(sequence_input)
        
        # LSTM layer
        x = LSTM(256, return_sequences=False)(processed_sequence)
        x = Dropout(0.5)(x)
        
        # Output layers
        gender_output = Dense(1, activation='sigmoid', name='gender_output')(x)
        age_output = Dense(1, activation='relu', name='age_output')(x)
        
        # Create model
        model = Model(
            inputs=sequence_input,
            outputs=[gender_output, age_output],
            name='lstm_model'
        )
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss={
                'gender_output': BinaryCrossentropy(),
                'age_output': MAE()
            },
            metrics={
                'gender_output': [
                    'accuracy',
                    Precision(name='precision'),
                    Recall(name='recall'),
                    self.f1_score
                ],
                'age_output': ['mae']
            }
        )
        
        return model
    
    def build_gru_model(self):
        """Build a GRU model for sequence processing"""
        # Input layer for sequences
        sequence_input = Input(shape=(self.sequence_length,) + self.input_shape, name='sequence_input')
        
        # Process each frame through the feature extractor
        processed_sequence = TimeDistributed(self.feature_extractor)(sequence_input)
        
        # GRU layer
        x = GRU(256, return_sequences=False)(processed_sequence)
        x = Dropout(0.5)(x)
        
        # Output layers
        gender_output = Dense(1, activation='sigmoid', name='gender_output')(x)
        age_output = Dense(1, activation='relu', name='age_output')(x)
        
        # Create model
        model = Model(
            inputs=sequence_input,
            outputs=[gender_output, age_output],
            name='gru_model'
        )
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss={
                'gender_output': BinaryCrossentropy(),
                'age_output': MAE()
            },
            metrics={
                'gender_output': [
                    'accuracy',
                    Precision(name='precision'),
                    Recall(name='recall'),
                    self.f1_score
                ],
                'age_output': ['mae']
            }
        )
        
        return model
    
    @staticmethod
    def f1_score(y_true, y_pred):
        """Custom F1 score metric"""
        # Convert y_true to float32 to match y_pred's type
        y_true = tf.cast(y_true, tf.float32)
        
        # Convert predictions to binary (0 or 1)
        y_pred = tf.round(y_pred)
        
        # Calculate true positives, false positives, and false negatives
        tp = tf.reduce_sum(tf.cast(y_true * y_pred, tf.float32))
        fp = tf.reduce_sum(tf.cast((1 - y_true) * y_pred, tf.float32))
        fn = tf.reduce_sum(tf.cast(y_true * (1 - y_pred), tf.float32))
        
        # Calculate precision and recall
        precision = tp / (tp + fp + tf.keras.backend.epsilon())
        recall = tp / (tp + fn + tf.keras.backend.epsilon())
        
        # Calculate F1 score
        f1 = 2 * (precision * recall) / (precision + recall + tf.keras.backend.epsilon())
        return f1
