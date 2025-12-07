import os
import argparse
import tensorflow as tf
from datetime import datetime
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
# Lưu ý dấu chấm . ở trước models và data_loader là bắt buộc
from .models import FaceAnalysisModels
from .data_loader import DataGenerator, UTKFaceGenerator

class Trainer:
    def __init__(self, model_type='mlp', data_dir=None, input_shape=(224, 224, 3), sequence_length=10, batch_size=32):
        self.model_type = model_type
        self.data_dir = data_dir
        self.input_shape = input_shape
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        
        self.models = FaceAnalysisModels(input_shape, sequence_length)
        self.model = self._get_model()
        
        # Check if we need flat input (MLP) or sequence input (LSTM/GRU)
        self.flat_sequence = (model_type == 'mlp')
        self.callbacks = self._get_callbacks()

    def _get_model(self):
        if self.model_type == 'mlp': return self.models.build_mlp_model()
        elif self.model_type == 'lstm': return self.models.build_lstm_model()
        elif self.model_type == 'gru': return self.models.build_gru_model()
        else: raise ValueError(f"Unknown model type: {self.model_type}")

    def _get_callbacks(self):
        log_dir = os.path.join('logs', 'fit', datetime.now().strftime('%Y%m%d-%H%M%S'))
        os.makedirs('models', exist_ok=True)
        return [
            ModelCheckpoint(
                filepath=os.path.join('models', f'{self.model_type}_best_model.h5'),
                monitor='val_gender_output_f1_score', mode='max', save_best_only=True, verbose=1
            ),
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=5, verbose=1),
            TensorBoard(log_dir=log_dir, histogram_freq=1)
        ]

    def train(self, epochs=50):
        # Select Generator
        if self.data_dir and os.path.exists(self.data_dir):
            print(f"Loading REAL data from {self.data_dir}...")
            train_gen_obj = UTKFaceGenerator(
                self.data_dir, batch_size=self.batch_size, img_size=self.input_shape[:2],
                sequence_length=self.sequence_length, flat_sequence=self.flat_sequence, validation=False
            )
            val_gen_obj = UTKFaceGenerator(
                self.data_dir, batch_size=self.batch_size, img_size=self.input_shape[:2],
                sequence_length=self.sequence_length, flat_sequence=self.flat_sequence, validation=True
            )
            train_gen = train_gen_obj.generate()
            val_gen = val_gen_obj.generate()
            steps_per_epoch = len(train_gen_obj)
            validation_steps = len(val_gen_obj)
        else:
            print("Warning: data_dir not found or not provided. Using DUMMY data.")
            dummy = DataGenerator(
                img_size=self.input_shape[:2], sequence_length=self.sequence_length, 
                batch_size=self.batch_size, flat_sequence=self.flat_sequence
            )
            train_gen = dummy.dummy_data_generator()
            val_gen = dummy.dummy_data_generator()
            steps_per_epoch = 100
            validation_steps = 20

        self.model.summary()
        return self.model.fit(
            x=train_gen, steps_per_epoch=steps_per_epoch,
            validation_data=val_gen, validation_steps=validation_steps,
            epochs=epochs, callbacks=self.callbacks, verbose=1
        )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='mlp', choices=['mlp', 'lstm', 'gru'])
    parser.add_argument('--data_dir', type=str, default=None, help='Path to UTKFace dataset')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()

    trainer = Trainer(
        model_type=args.model, data_dir=args.data_dir,
        batch_size=args.batch_size
    )
    trainer.train(epochs=args.epochs)

if __name__ == '__main__':
    main()