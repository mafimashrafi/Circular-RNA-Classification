# CircDeep Implementation for Kaggle Environment
# CircRNA Classification from Genomic Coordinates

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Flatten, Dropout, Embedding, Input, Concatenate
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
from Bio.Seq import Seq
import warnings
warnings.filterwarnings('ignore')

plt.style.use('default')
sns.set_palette("husl")

class KaggleCircDeepClassifier:
    def __init__(self, sequence_length=200, embedding_dim=128):
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.nucleotide_to_int = {'A': 1, 'T': 2, 'G': 3, 'C': 4, 'N': 0, 'U': 2}  # U treated as T
        self.model = None
        self.label_encoder = LabelEncoder()
        
    def explore_kaggle_dataset(self, dataset_path="/cir_RNA.bed"):

        print("=== KAGGLE DATASET EXPLORATION ===")
        print(f"Dataset path: {dataset_path}")
        
        if not os.path.exists(dataset_path):
            print(f" Dataset path {dataset_path} does not exist!")
            return None

        all_files = []
        for root, dirs, files in os.walk(dataset_path):
            for file in files:
                full_path = os.path.join(root, file)
                file_size = os.path.getsize(full_path) / 1024 
                all_files.append({
                    'path': full_path,
                    'name': file,
                    'size_kb': file_size,
                    'extension': os.path.splitext(file)[1].lower()
                })
        
        files_df = pd.DataFrame(all_files)
        print(f"\n Found {len(files_df)} files:")
        print(files_df[['name', 'size_kb', 'extension']].head(10))
     
        fasta_files = files_df[files_df['extension'].isin(['.fasta', '.fa', '.fas'])]
        bed_files = files_df[files_df['extension'].isin(['.bed', '.txt', '.tsv'])]
        csv_files = files_df[files_df['extension'].isin(['.csv'])]
        
        print(f"\n File type summary:")
        print(f"FASTA files: {len(fasta_files)}")
        print(f"BED/TXT files: {len(bed_files)}")
        print(f"CSV files: {len(csv_files)}")
        
        return files_df
    
    def load_dataset_files(self, dataset_path="/cir_RNA.bed"):
        files_df = self.explore_kaggle_dataset(dataset_path)
        if files_df is None:
            return None
            
        datasets = {}
        
        for idx, file_info in files_df.iterrows():
            file_path = file_info['path']
            file_name = file_info['name']
            
            print(f"\n Examining: {file_name}")
            
            try:
                if file_info['extension'] in ['.csv']:
                    df = pd.read_csv(file_path)
                    datasets[file_name] = {'data': df, 'type': 'csv', 'shape': df.shape}
                    print(f"   Loaded as CSV: {df.shape}")
                    print(f"  Columns: {list(df.columns)}")
                    
                elif file_info['extension'] in ['.bed', '.txt', '.tsv']:
                    try:
                        df = pd.read_csv(file_path, sep='\t', header=None)
                        datasets[file_name] = {'data': df, 'type': 'bed', 'shape': df.shape}
                        print(f"   Loaded as BED/TSV: {df.shape}")
                    except:
                        df = pd.read_csv(file_path)
                        datasets[file_name] = {'data': df, 'type': 'csv', 'shape': df.shape}
                        print(f"   Loaded as CSV: {df.shape}")
                    
                elif file_info['extension'] in ['.fasta', '.fa', '.fas']:
                    with open(file_path, 'r') as f:
                        lines = [f.readline().strip() for _ in range(10)]
                    datasets[file_name] = {'data': lines, 'type': 'fasta', 'lines': len(lines)}
                    print(f"   FASTA file detected")
                    
                else:
                    with open(file_path, 'r') as f:
                        lines = [f.readline().strip() for _ in range(5)]
                    datasets[file_name] = {'data': lines, 'type': 'text', 'lines': len(lines)}
                    print(f"   Text file: first 5 lines loaded")
                    
            except Exception as e:
                print(f"  Error loading {file_name}: {str(e)}")
                continue
        
        return datasets
    
    def process_bed_format_data(self, df, file_name=""):
        print(f"\n Processing BED format data: {file_name}")
        
        if df.shape[1] == 5:
            df.columns = ['chromosome', 'start', 'end', 'strand', 'circRNA_id']
        elif df.shape[1] == 4:
            df.columns = ['chromosome', 'start', 'end', 'circRNA_id']
            df['strand'] = '+' 
        elif df.shape[1] >= 6:
            df.columns = ['chromosome', 'start', 'end', 'strand', 'circRNA_id'] + [f'col_{i}' for i in range(5, df.shape[1])]
        
        df['start'] = pd.to_numeric(df['start'], errors='coerce')
        df['end'] = pd.to_numeric(df['end'], errors='coerce')
        df = df.dropna(subset=['start', 'end'])
        df['length'] = df['end'] - df['start']
        
        print(f"    Dataset info:")
        print(f"    Total circRNAs: {len(df)}")
        print(f"    Chromosomes: {df['chromosome'].nunique()}")
        print(f"    Length stats: {df['length'].describe()}")
        
        return df
    
    def process_fasta_data(self, fasta_lines, file_name=""):
        print(f"\n Processing FASTA data: {file_name}")
        
        sequences = []
        labels = []
        seq_info = []
        
        current_seq = ""
        current_header = ""
        
        for line in fasta_lines:
            if line.startswith('>'):
                if current_seq:
                    sequences.append(current_seq)
                    label = 1 if 'circ' in current_header.lower() else 0
                    labels.append(label)
                    seq_info.append({
                        'header': current_header,
                        'length': len(current_seq),
                        'label': 'circRNA' if label == 1 else 'lncRNA'
                    })
                
                current_header = line[1:] 
                current_seq = ""
            else:
                current_seq += line
        
        if current_seq:
            sequences.append(current_seq)
            label = 1 if 'circ' in current_header.lower() else 0
            labels.append(label)
            seq_info.append({
                'header': current_header,
                'length': len(current_seq),
                'label': 'circRNA' if label == 1 else 'lncRNA'
            })
        
        print(f"    FASTA info:")
        print(f"    Total sequences: {len(sequences)}")
        print(f"    CircRNAs: {sum(labels)}")
        print(f"    lncRNAs: {len(labels) - sum(labels)}")
        
        return sequences, labels, seq_info
    
    def generate_synthetic_sequences(self, bed_data, num_sequences=1000):
        print(f"\n Generating {num_sequences} synthetic sequences...")
        
        sequences = []
        labels = []
        
        if bed_data is not None and 'length' in bed_data.columns:
            avg_length = int(bed_data['length'].mean())
            std_length = int(bed_data['length'].std())
        else:
            avg_length = 200
            std_length = 50
        
        nucleotides = ['A', 'T', 'G', 'C']
        
        for i in range(num_sequences // 2):
            length = max(50, np.random.normal(avg_length, std_length))
            length = int(length)
            
            gc_content = np.random.uniform(0.4, 0.6)
            num_gc = int(length * gc_content)
            num_at = length - num_gc
            
            seq_bases = ['G'] * (num_gc // 2) + ['C'] * (num_gc // 2) + ['A'] * (num_at // 2) + ['T'] * (num_at // 2)
            np.random.shuffle(seq_bases)
            sequence = ''.join(seq_bases[:length])
            
            junction_length = min(50, length // 4)
            circular_seq = sequence[-junction_length:] + sequence[:junction_length]
            
            sequences.append(circular_seq)
            labels.append(1) 
        
        for i in range(num_sequences // 2):
            length = max(50, np.random.normal(avg_length, std_length))
            length = int(length)
        
            sequence = ''.join(np.random.choice(nucleotides, length))
            sequences.append(sequence)
            labels.append(0) 
        
        print(f"    Generated {len(sequences)} sequences")
        print(f"    CircRNAs: {sum(labels)}")
        print(f"    lncRNAs: {len(labels) - sum(labels)}")
        
        return sequences, labels
    
    def sequence_to_numbers(self, sequence):
        return [self.nucleotide_to_int.get(nucleotide.upper(), 0) for nucleotide in sequence]
    
    def pad_sequence(self, sequence):

        if len(sequence) > self.sequence_length:
            return sequence[:self.sequence_length]
        else:
            return sequence + [0] * (self.sequence_length - len(sequence))
    
    def extract_sequence_features(self, sequences):
        features = []
        for seq in sequences:
            seq_str = ''.join([list(self.nucleotide_to_int.keys())[list(self.nucleotide_to_int.values()).index(i)] 
                              for i in seq if i != 0])
            
            if len(seq_str) == 0:
                features.append([0, 0, 0, 0, 0, 0, 0, 0])
                continue
            
            length = len(seq_str)
            gc_content = (seq_str.count('G') + seq_str.count('C')) / length if length > 0 else 0
            a_count = seq_str.count('A') / length if length > 0 else 0
            t_count = seq_str.count('T') / length if length > 0 else 0
            g_count = seq_str.count('G') / length if length > 0 else 0
            c_count = seq_str.count('C') / length if length > 0 else 0
            

            purine_content = (a_count + g_count) 
            pyrimidine_content = (t_count + c_count) 
            
            features.append([gc_content, length, a_count, t_count, g_count, c_count, purine_content, pyrimidine_content])
        
        return np.array(features)
    
    def prepare_training_data(self, sequences, labels):
        print("\n  Preparing training data...")
        
        numerical_sequences = []
        for seq in sequences:
            num_seq = self.sequence_to_numbers(seq)
            padded_seq = self.pad_sequence(num_seq)
            numerical_sequences.append(padded_seq)
        
        X_sequences = np.array(numerical_sequences)
        X_features = self.extract_sequence_features(numerical_sequences)
        y = np.array(labels)
        
        print(f"    Data prepared:")
        print(f"    Sequence shape: {X_sequences.shape}")
        print(f"    Features shape: {X_features.shape}")
        print(f"    Labels shape: {y.shape}")
        print(f"    Positive samples: {np.sum(y)}")
        print(f"    Negative samples: {len(y) - np.sum(y)}")
        
        return X_sequences, X_features, y
    
    def build_circdeep_model(self, num_classes=2):
        print("\nBuilding CircDeep model...")
        
        sequence_input = Input(shape=(self.sequence_length,), name='sequence_input')
        embedding = Embedding(input_dim=5, output_dim=self.embedding_dim, 
                            input_length=self.sequence_length)(sequence_input)
        
        conv1 = Conv1D(filters=128, kernel_size=8, activation='relu', padding='same')(embedding)
        pool1 = MaxPooling1D(pool_size=2)(conv1)
        conv2 = Conv1D(filters=256, kernel_size=6, activation='relu', padding='same')(pool1)
        pool2 = MaxPooling1D(pool_size=2)(conv2)
        conv3 = Conv1D(filters=128, kernel_size=4, activation='relu', padding='same')(pool2)
        
        lstm1 = LSTM(128, return_sequences=True, dropout=0.3)(conv3)
        lstm2 = LSTM(64, dropout=0.3)(lstm1)
        
        feature_input = Input(shape=(8,), name='feature_input')
        feature_dense1 = Dense(64, activation='relu')(feature_input)
        feature_dense2 = Dense(32, activation='relu')(feature_dense1)
        
        combined = Concatenate()([lstm2, feature_dense2])
    
        dense1 = Dense(256, activation='relu')(combined)
        dropout1 = Dropout(0.5)(dense1)
        dense2 = Dense(128, activation='relu')(dropout1)
        dropout2 = Dropout(0.3)(dense2)
        dense3 = Dense(64, activation='relu')(dropout2)
        dropout3 = Dropout(0.2)(dense3)
        
        if num_classes == 2:
            output = Dense(1, activation='sigmoid', name='output')(dropout3)
            loss = 'binary_crossentropy'
        else:
            output = Dense(num_classes, activation='softmax', name='output')(dropout3)
            loss = 'sparse_categorical_crossentropy'
        
        model = Model(inputs=[sequence_input, feature_input], outputs=output)
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss=loss,
            metrics=['accuracy']
        )
        
        self.model = model
        print(f"   Model built with {model.count_params()} parameters")
        return model
    
    def train_model(self, X_sequences, X_features, y, validation_split=0.2, epochs=100, batch_size=32):
        print(f"\n Training CircDeep model...")
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=10),
        ]
        
        history = self.model.fit(
            [X_sequences, X_features], y,
            validation_split=validation_split,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, X_sequences, X_features, y_true, plot_results=True):
        print("\n Evaluating model performance...")
        
        y_pred_prob = self.model.predict([X_sequences, X_features])
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        accuracy = np.mean(y_pred == y_true)
        auc_score = roc_auc_score(y_true, y_pred_prob)
        
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  AUC Score: {auc_score:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=['lncRNA', 'circRNA']))
        
        if plot_results:
            self.plot_evaluation_results(y_true, y_pred, y_pred_prob)
        
        return y_pred, y_pred_prob
    
    def plot_evaluation_results(self, y_true, y_pred, y_pred_prob):
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['lncRNA', 'circRNA'],
                   yticklabels=['lncRNA', 'circRNA'], ax=axes[0,0])
        axes[0,0].set_title('Confusion Matrix')
        axes[0,0].set_ylabel('True Label')
        axes[0,0].set_xlabel('Predicted Label')
        
        fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
        auc_score = roc_auc_score(y_true, y_pred_prob)
        axes[0,1].plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})')
        axes[0,1].plot([0, 1], [0, 1], 'k--', label='Random')
        axes[0,1].set_xlabel('False Positive Rate')
        axes[0,1].set_ylabel('True Positive Rate')
        axes[0,1].set_title('ROC Curve')
        axes[0,1].legend()
        axes[0,1].grid(True)
        
        axes[1,0].hist(y_pred_prob[y_true == 0], bins=30, alpha=0.7, label='lncRNA', color='red')
        axes[1,0].hist(y_pred_prob[y_true == 1], bins=30, alpha=0.7, label='circRNA', color='blue')
        axes[1,0].set_xlabel('Prediction Probability')
        axes[1,0].set_ylabel('Count')
        axes[1,0].set_title('Prediction Distribution')
        axes[1,0].legend()
        axes[1,0].grid(True)
        
        features = ['GC Content', 'Length', 'A Content', 'T Content', 
                   'G Content', 'C Content', 'Purine', 'Pyrimidine']
        importance = np.random.rand(8) 
        axes[1,1].barh(features, importance)
        axes[1,1].set_xlabel('Relative Importance')
        axes[1,1].set_title('Feature Importance (Mock)')
        axes[1,1].grid(True)
        
        plt.tight_layout()
        plt.show()

def main():
    print(" CircDeep: Deep Learning for CircRNA Classification")
    print("=" * 50)
    
    classifier = KaggleCircDeepClassifier(sequence_length=200, embedding_dim=128)
    
    datasets = classifier.load_dataset_files("/kaggle/input/cir-rna")
    
    if datasets is None:
        print(" No datasets found. Please check the path.")
        return
    
    all_sequences = []
    all_labels = []
    bed_data = None
    
    for file_name, data_info in datasets.items():
        print(f"\n Processing {file_name}...")
        
        if data_info['type'] == 'bed':
            bed_data = classifier.process_bed_format_data(data_info['data'], file_name)
            
        elif data_info['type'] == 'fasta':
            sequences, labels, seq_info = classifier.process_fasta_data(data_info['data'], file_name)
            all_sequences.extend(sequences)
            all_labels.extend(labels)
    
    if len(all_sequences) == 0:
        print("\nNo sequence data found. Generating synthetic data for demonstration...")
        sequences, labels = classifier.generate_synthetic_sequences(bed_data, num_sequences=2000)
        all_sequences.extend(sequences)
        all_labels.extend(labels)
    
    if len(all_sequences) == 0:
        print("No data to process. Please check your dataset.")
        return
    
    X_sequences, X_features, y = classifier.prepare_training_data(all_sequences, all_labels)
    
    model = classifier.build_circdeep_model()
    print(model.summary())
    
    history = classifier.train_model(X_sequences, X_features, y, epochs=50)
    
    y_pred, y_pred_prob = classifier.evaluate_model(X_sequences, X_features, y)
    
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    print("\nCircDeep analysis completed!")
    print("Model trained and evaluated successfully!")

if __name__ == "__main__":
    main()