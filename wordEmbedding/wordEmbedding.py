"""
This code is just an implementation of the word embedding logic for educational purposes
the weights on this model are not trained, in that way, the output points to nothing.
"""
import numpy as np

class wordEmbeddings():
    def __init__(self):
        self.vocab = ["troll", "is", "great", "elf"]
        self.input = [1,0,0,0]
        embedding_dim = 2
        self.weights = np.random.uniform(-1, 1, (len(self.vocab), embedding_dim))
        self.sumAfterActivation()

    def activation(self, x):
        # Example: y = x
        return x

    def softmax(self, x):
        """
        Applies softmax to a 1D numpy array.
        """
        e_x = np.exp(x - np.max(x))  # for numerical stability
        return e_x / np.sum(e_x)

    def sumAfterActivation(self):
        activated = self.activation(self.weights)
        row_sums = np.sum(activated, axis=1)  # Shape (4,)
        # Multiply each row sum by the corresponding input value
        multiplied = row_sums * np.array(self.input)  # Element-wise multiplication
        softmax_output = self.softmax(multiplied)
        print(softmax_output)

if __name__ == "__main__":
    model = wordEmbeddings()