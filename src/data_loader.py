import os
import numpy as np
import cv2
import glob
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

class DataGenerator:
    """Dummy generator for testing when no real data is available"""
    def __init__(self, img_size=(224, 224), sequence_length=10, batch_size=32, flat_sequence=False):
        self.img_size = img_size
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.flat_sequence = flat_sequence
        self.augmentor = ImageDataGenerator(
            rotation_range=10, width_shift_range=0.1, height_shift_range=0.1,
            zoom_range=0.1, horizontal_flip=True, preprocessing_function=preprocess_input
        )

    def create_sequence(self, image):
        img = np.expand_dims(image, 0)
        if self.flat_sequence:
             return next(self.augmentor.flow(img, batch_size=1))[0]
        sequence = []
        for _ in range(self.sequence_length):
            _ = next(self.augmentor.flow(np.zeros((1,) + self.img_size + (3,)), batch_size=1))
            augmented_img = next(self.augmentor.flow(img, batch_size=1))[0]
            sequence.append(augmented_img)
        return np.array(sequence)

    def dummy_data_generator(self):
        while True:
            batch_images, batch_genders, batch_ages = [], [], []
            for _ in range(self.batch_size):
                img = np.random.randint(0, 255, self.img_size + (3,), dtype=np.uint8)
                seq = self.create_sequence(img)
                batch_images.append(seq)
                batch_genders.append(np.random.randint(0, 2))
                batch_ages.append(np.random.randint(0, 101))
            
            X = np.array(batch_images)
            if self.flat_sequence:
                X = X.reshape((-1,) + self.img_size + (3,))
            else:
                X = X.reshape((-1, self.sequence_length) + self.img_size + (3,))
            yield (X, {'gender_output': np.array(batch_genders), 'age_output': np.array(batch_ages)})

class UTKFaceGenerator:
    """Real data generator for UTKFace dataset"""
    def __init__(self, data_dir, batch_size=32, img_size=(224, 224), sequence_length=10, flat_sequence=False, validation=False):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.img_size = img_size
        self.sequence_length = sequence_length
        self.flat_sequence = flat_sequence
        
        # UTKFace format: age_gender_race_date.jpg
        all_files = glob.glob(os.path.join(data_dir, "*.jpg"))
        if not all_files:
             # Try subfolders if user extracted it that way
             all_files = glob.glob(os.path.join(data_dir, "*", "*.jpg"))
        
        if not all_files:
            raise ValueError(f"No .jpg files found in {data_dir}. Please check the path.")

        # Split 80/20
        train_files, val_files = train_test_split(all_files, test_size=0.2, random_state=42)
        self.files = val_files if validation else train_files
        self.indexes = np.arange(len(self.files))
        
        self.augmentor = ImageDataGenerator(
            rotation_range=10, width_shift_range=0.1, height_shift_range=0.1,
            zoom_range=0.1, horizontal_flip=True, preprocessing_function=preprocess_input
        )

    def __len__(self):
        return int(np.floor(len(self.files) / self.batch_size))

    def parse_filename(self, filename):
        try:
            base = os.path.basename(filename)
            parts = base.split('_')
            age = int(parts[0])
            gender = int(parts[1]) # 0: male, 1: female
            return age, gender
        except:
            return None, None

    def generate(self):
        while True:
            np.random.shuffle(self.indexes)
            for i in range(0, len(self.indexes), self.batch_size):
                batch_indexes = self.indexes[i:i+self.batch_size]
                if len(batch_indexes) < self.batch_size: continue

                batch_images, batch_genders, batch_ages = [], [], []
                
                for idx in batch_indexes:
                    fpath = self.files[idx]
                    age, gender = self.parse_filename(fpath)
                    if age is None: continue
                    
                    img = cv2.imread(fpath)
                    if img is None: continue
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, self.img_size)
                    
                    # Logic: Flat vs Sequence
                    img_expanded = np.expand_dims(img, 0)
                    if self.flat_sequence:
                        # MLP: Return single augmented image
                        aug_img = next(self.augmentor.flow(img_expanded, batch_size=1))[0]
                        batch_images.append(aug_img)
                    else:
                        # LSTM/GRU: Simulate video by augmenting the SAME image multiple times
                        seq = []
                        for _ in range(self.sequence_length):
                            _ = next(self.augmentor.flow(np.zeros((1,)+self.img_size+(3,)), batch_size=1)) # reset seed
                            aug = next(self.augmentor.flow(img_expanded, batch_size=1))[0]
                            seq.append(aug)
                        batch_images.append(np.array(seq))
                        
                    batch_genders.append(gender)
                    batch_ages.append(age)
                
                if not batch_images: continue
                
                X = np.array(batch_images)
                y = {'gender_output': np.array(batch_genders), 'age_output': np.array(batch_ages)}
                yield X, y