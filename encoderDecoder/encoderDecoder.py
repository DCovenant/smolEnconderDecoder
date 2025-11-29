"""
Basic encoder decoder model that predicts the translation of a phrase
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

class Embeddings():
    def __init__(self):
        #Vocab input and output
        self.src_vocab = ["<SOS>","lets","go","hello","world","<EOS>"]
        self.tgt_vocab = ["<SOS>","vamos","ir","hola","mundo","<EOS>"]   

        # Print all words with indexes
        self.src_word_to_idx = {word: idx for idx, word in enumerate(self.src_vocab)}
        self.tgt_word_to_idx = {word: idx for idx, word in enumerate(self.tgt_vocab)}

        #Creates embedding vector formula
        self.src_embedding = nn.Embedding(len(self.src_vocab), embedding_dim=2)
        self.tgt_embedding = nn.Embedding(len(self.tgt_vocab), embedding_dim=2)
        
        # Train the embeddings
        self.train_embeddings()

    def train_embeddings(self):
        pairs = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]

        optimizer = torch.optim.Adam([
            {'params': self.src_embedding.parameters()},
            {'params': self.tgt_embedding.parameters()}
        ], lr=0.1)

        loss_fn = nn.MSELoss()

        # Training loop
        num_epochs = 100
        for epoch in range(num_epochs):
            total_loss = 0
            for src_idx, tgt_idx in pairs:
                # Get embeddings for the pair
                src_embed = self.src_embedding(torch.tensor([src_idx]))
                tgt_embed = self.tgt_embedding(torch.tensor([tgt_idx]))
                
                # Compute loss (distance between embeddings)
                loss = loss_fn(src_embed, tgt_embed)
                total_loss += loss.item()
                
                # Backprop
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            if epoch % 20 == 0:
                print(f"Epoch {epoch}, Loss: {total_loss / len(pairs):.4f}")

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size * 2, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)
    
    def forward(self, hidden, encoder_outputs):
        # hidden: (1, batch_size, hidden_size) - decoder's previous hidden state
        # encoder_outputs: (batch_size, src_len, hidden_size)
        
        src_len = encoder_outputs.shape[1]
        hidden = hidden.squeeze(0).unsqueeze(1).repeat(1, src_len, 1)  # (batch_size, src_len, hidden_size)
        
        # Compute attention scores
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))  # (batch_size, src_len, hidden_size)
        attention_scores = self.v(energy).squeeze(2)  # (batch_size, src_len)
        
        # Apply softmax to get attention weights
        attn_weights = torch.softmax(attention_scores, dim=1)  # (batch_size, src_len)
        
        # Compute context vector (weighted sum of encoder outputs)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs)  # (batch_size, 1, hidden_size)
        
        return context, attn_weights

class Encoder(nn.Module):  # Inherit from nn.Module for proper parameter handling
    def __init__(self, input_size=2, hidden_size=2, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
    
    def forward(self, x):
        # x: (batch_size, seq_len, input_size) e.g., embedded sequence
        output, (hidden, cell) = self.lstm(x)
        return output, hidden, cell  # Return for decoder or further use

class Decoder(nn.Module):  # Basic decoder example (expand as needed)
    def __init__(self, input_size=2, hidden_size=2, output_size=4):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x, hidden, cell):
        # x: (batch_size, 1, input_size) - embedded target word
        # hidden: (1, batch_size, hidden_size)
        
        output, (hidden, cell) = self.lstm(x, (hidden, cell))
        output = self.fc(hidden.squeeze(0))  # (batch_size, output_size)
        return output, hidden, cell

def train_model(embeddings, encoder, decoder, src_sentence, tgt_sentence, num_epochs=100, lr=0.01):
    # Optimizer for all trainable parts
    optimizer = torch.optim.Adam([
        {'params': encoder.parameters()},
        {'params': decoder.parameters()},
        {'params': embeddings.src_embedding.parameters()},
        {'params': embeddings.tgt_embedding.parameters()}
    ], lr=lr)
    
    loss_fn = nn.CrossEntropyLoss()
    
    # Convert sentences to indices
    src_indices = torch.tensor([embeddings.src_word_to_idx[word] for word in src_sentence]).unsqueeze(0)
    # Target: exclude <SOS> from targets we predict (we only use it as input)
    tgt_indices = torch.tensor([embeddings.tgt_word_to_idx[word] for word in tgt_sentence[1:]])  # Skip <SOS>
    
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        
        # Encode source
        src_embedded = embeddings.src_embedding(src_indices)
        encoder_outputs, enc_hidden, enc_cell = encoder(src_embedded)  # Get encoder_outputs
        
        # Decode with teacher forcing
        loss = 0
        hidden, cell = enc_hidden, enc_cell
        # Start with <SOS> token
        input_token = torch.tensor([[embeddings.tgt_word_to_idx["<SOS>"]]])
        
        # Predict the rest of the sequence (after <SOS>)
        for i in range(len(tgt_indices)):
            input_embedded = embeddings.tgt_embedding(input_token)
            output, hidden, cell = decoder(input_embedded, hidden, cell)
            loss += loss_fn(output, tgt_indices[i].unsqueeze(0))
            # Teacher forcing: use actual next word as input
            input_token = tgt_indices[i].unsqueeze(0).unsqueeze(0)

        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

if __name__ == "__main__":
    # Example usage
    embeddings = Embeddings()
    encoder = Encoder(input_size=2, hidden_size=2)
    decoder = Decoder(input_size=2, hidden_size=2, output_size=len(embeddings.tgt_vocab))
    
    # Train on multiple sentence pairs
    training_pairs = [
        (["<SOS>", "lets", "go"], ["<SOS>", "vamos", "ir", "<EOS>"]),
        (["<SOS>", "hello", "world"], ["<SOS>", "hola", "mundo", "<EOS>"]),
    ]
    for src_sentence, tgt_sentence in training_pairs:
        train_model(embeddings, encoder, decoder, src_sentence, tgt_sentence, num_epochs=100)
    
    # Test inference: Generate full sequence until <EOS>
    src_embedded = embeddings.src_embedding(torch.tensor([[1, 2]]))  # "lets", "go"
    _, src_hidden, src_cell = encoder(src_embedded)
    
    # Start decoding with <SOS>
    predicted_words = []
    input_token = torch.tensor([[0]])  # <SOS>
    hidden, cell = src_hidden, src_cell
    
    max_len = 10  # Prevent infinite loop
    for _ in range(max_len):
        input_embedded = embeddings.tgt_embedding(input_token)
        output, hidden, cell = decoder(input_embedded, hidden, cell)
        probabilities = torch.softmax(output, dim=1)
        predicted_index = torch.argmax(probabilities, dim=1)
        predicted_word = embeddings.tgt_vocab[predicted_index.item()]
        predicted_words.append(predicted_word)
        
        if predicted_word == "<EOS>":
            break
        input_token = predicted_index.unsqueeze(0)
    
    print(f"Predicted sequence: {predicted_words}")
    

