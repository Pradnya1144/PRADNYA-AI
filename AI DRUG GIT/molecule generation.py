import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from rdkit import Chem
from rdkit.Chem import Descriptors

# Load dataset and extract SMILES
df = pd.read_excel('/Users/pradnyakamble/Desktop/COLLEGE VS CODES AND JUPYTER DATA/AI DRUG GIT/drug dataset (2).xlsx')
smiles_list = df['SMILES'].tolist()

# Create character indices
all_chars = sorted(list(set(''.join(smiles_list))))
char_to_idx = {c: i+1 for i, c in enumerate(all_chars)}
idx_to_char = {i: c for c, i in char_to_idx.items()}
vocab_size = len(all_chars) + 1

# Prepare sequences and labels
max_len = max(len(s) for s in smiles_list)
sequences, next_chars = [], []
for smile in smiles_list:
    for i in range(1, len(smile)):
        seq = smile[:i]
        next_char = smile[i]
        sequences.append([char_to_idx[c] for c in seq])
        next_chars.append(char_to_idx[next_char])
X = pad_sequences(sequences, maxlen=max_len, padding='pre')
y = to_categorical(next_chars, num_classes=vocab_size)

# Build LSTM model
model = Sequential([
    Embedding(vocab_size, 50, input_length=max_len),
    LSTM(128),
    Dense(vocab_size, activation='softmax')
])
model.compile(loss='categorical_crossentropy', optimizer='adam')

# Train model (adjust epochs for training duration)
model.fit(X, y, epochs=20, batch_size=128)

# Generate new SMILES strings
def generate_smiles(model, seed, length=100):
    generated = seed
    for _ in range(length):
        seq = [char_to_idx.get(c, 0) for c in generated]
        seq_pad = pad_sequences([seq], maxlen=max_len, padding='pre')
        preds = model.predict(seq_pad, verbose=0)[0]
        next_index = np.argmax(preds)
        next_char = idx_to_char.get(next_index, '')
        generated += next_char
        if len(generated) > max_len*2:
            break
    return generated

# Generate and validate new molecules
for seed_smile in smiles_list[:5]:
    print("Seed:", seed_smile)
    new_smile = generate_smiles(model, seed_smile[:10])
    mol = Chem.MolFromSmiles(new_smile)
    print("Generated SMILES:", new_smile)
    print("Valid molecule:", mol is not None)
    if mol:
        print("Molecular Weight:", Descriptors.MolWt(mol))
    print()
