
# Encoder-Decoder Model for Sequence-to-Sequence Translation

## Introduction

This script was created as part of my journey to deeply understand the underlying processes of modern neural network architectures. Rather than relying solely on high-level frameworks and pre-built models, I wanted to implement the core components from scratch to grasp how encoder-decoder models actually work at a fundamental level. This hands-on approach has been invaluable in demystifying how state-of-the-art models like transformers and large language models process sequential data.

All the material and concepts used in this implementation were learned through **StatQuest** videos, which provide excellent explanations of machine learning concepts in an accessible and intuitive way.

## What This Script Does

This is a basic **encoder-decoder model** that performs sequence-to-sequence translation. Specifically, it translates simple English phrases to Spanish:
- "lets go" → "vamos"
- "hello world" → "hola mundo"

The model demonstrates the core architecture used in neural machine translation, consisting of:
1. **Embeddings**: Converting words to dense vector representations
2. **Encoder**: Processing the input sequence using LSTM cells
3. **Decoder**: Generating the output sequence step-by-step
4. **Attention Mechanism**: Allowing the decoder to focus on relevant parts of the input

## Architecture Components

### 1. Embeddings (`Embeddings` class)
- Creates learnable vector representations for both source (English) and target (Spanish) vocabularies
- Each word is mapped to a 2-dimensional embedding vector
- Embeddings are trained to align corresponding words in both languages (e.g., "hello" and "hola" have similar embeddings)

### 2. Encoder (`Encoder` class)
- Uses an LSTM (Long Short-Term Memory) network to process the input sequence
- Takes embedded word vectors as input
- Produces:
  - **Output**: Hidden states for all time steps (used for attention)
  - **Hidden state**: Short-term memory (final state)
  - **Cell state**: Long-term memory (final state)
- These final states serve as the "context vector" that encodes the meaning of the entire input sequence

### 3. Attention Mechanism (`Attention` class)
- Computes similarity scores between the decoder's current state and all encoder outputs
- Allows the decoder to "attend to" or focus on specific parts of the input when generating each output word
- Uses the Bahdanau (additive) attention mechanism with learnable weights
- Produces attention weights that indicate which input words are most relevant for the current decoding step

### 4. Decoder (`Decoder` class)
- Uses another LSTM network to generate the output sequence
- Takes:
  - Embedded target word (starting with `<SOS>` - Start Of Sequence)
  - Previous hidden and cell states (initialized from the encoder's context vector)
- Generates predictions for the next word in the sequence
- During training, uses **teacher forcing** (feeding the correct previous word as input)
- During inference, uses its own predictions as input for the next step

## Training Process

The model is trained using:
- **Cross-Entropy Loss**: Measures how well predicted word probabilities match the actual target words
- **Teacher Forcing**: During training, the decoder receives the correct previous word as input, helping it learn faster
- **Adam Optimizer**: Adaptive learning rate optimization for all trainable parameters (embeddings, encoder, decoder)

Training occurs on sentence pairs, where the model learns to:
1. Encode the source sentence into a context vector
2. Decode that context vector into the target sentence
3. Use attention to focus on relevant source words at each decoding step

## Inference (Translation)

During inference (generating translations for new inputs):
1. The source sentence is embedded and passed through the encoder
2. The decoder starts with the `<SOS>` token
3. At each step:
   - The decoder predicts probabilities for the next word
   - The word with highest probability is selected
   - This word becomes the input for the next step
4. Generation continues until `<EOS>` (End Of Sequence) is predicted or a maximum length is reached

## Key Concepts Demonstrated

### Context Vectors
The encoder's final hidden state and cell state together form the "context vector" - a compressed representation of the entire input sequence. This vector captures the semantic meaning of the source sentence and is used to initialize the decoder.

### LSTM States
- **Hidden State (Short-term Memory)**: Represents the current output of the LSTM, passed to the next time step
- **Cell State (Long-term Memory)**: Internal memory that can preserve information over long sequences
- Both states are crucial for maintaining context throughout sequence processing

### Teacher Forcing
During training, instead of using the model's own predictions, we feed the correct target words as input at each step. This helps the model learn faster and more stably, though it can create a mismatch between training and inference behavior.

### Attention Weights
The attention mechanism computes weights that show how much "attention" the decoder pays to each encoder output. Higher weights mean higher importance. This allows the model to align input and output words dynamically, improving translation quality especially for longer sequences.

## Limitations and Learning Context

This is a **simplified educational implementation** designed for understanding core concepts:
- **Small vocabulary**: Only 6 words in each language
- **Tiny training set**: Just 2 sentence pairs
- **Small embedding dimension**: 2D embeddings (real models use 256-1024 dimensions)
- **Small hidden size**: 2-unit LSTM (real models use hundreds or thousands)
- **No evaluation metrics**: A production model would track BLEU scores, accuracy, etc.
- **Untrained weights initially**: The model starts with random weights and learns patterns from the limited training data

**Generalization**: Due to the small training set, this model won't generalize well to unseen inputs. It mainly demonstrates the architecture and training process. Real translation models are trained on millions of sentence pairs with much larger vocabularies and model capacities.

## Prerequisites and Related Files

To fully understand this implementation, I first needed to learn and implement several foundational concepts in separate files:

1. **`LSTM/lstm.py`**: Custom LSTM implementation to understand how LSTM cells work internally
   - Forward pass through forget gate, input gate, output gate
   - Cell state and hidden state updates
   - Backpropagation through time (BPTT)

2. **`wordEmbedding/wordEmbedding.py`**: Word embedding concepts
   - Converting words to dense vectors
   - Training embeddings to capture semantic relationships
   - Using embeddings as input to neural networks

3. **`seq2seq/seq2seq.py`**: Initial sequence-to-sequence architecture exploration
   - Basic encoder-decoder structure without attention
   - Understanding how context vectors transfer information

These prerequisite implementations were essential building blocks that helped me understand each component before combining them into this complete encoder-decoder model.

## How to Run

```bash
python3 encoderDecoder.py
```

The script will:
1. Train the embeddings to align source and target vocabularies
2. Train the encoder-decoder model on the two sentence pairs
3. Generate a translation for "lets go" and display the predicted sequence

## Learning Resources

All concepts in this implementation were learned from **StatQuest** videos by Josh Starmer, which provide clear, intuitive explanations of:
- Neural networks and backpropagation
- Recurrent Neural Networks (RNNs) and LSTMs
- Sequence-to-sequence models
- Attention mechanisms
- Word embeddings

## Future Improvements

To make this a more realistic translation model, one could:
- Expand the vocabulary to thousands of words
- Train on a large parallel corpus (e.g., English-Spanish sentence pairs)
- Increase embedding and hidden dimensions
- Add dropout for regularization
- Implement beam search for better inference
- Use pre-trained word embeddings (Word2Vec, GloVe)
- Evaluate using BLEU scores or other translation metrics
- Implement transformer architecture (self-attention) instead of RNNs

## Conclusion

This implementation serves as a learning tool to understand the fundamental mechanics of encoder-decoder models. By building each component from scratch and seeing how they interact, I've gained a much deeper appreciation for how modern NLP models work under the hood. While this is a toy example, the same architectural principles scale up to power state-of-the-art translation systems and language models used in production today.
