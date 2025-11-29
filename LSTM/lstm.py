"""
This code is just an implementation of the RNN for educational purposes
the weights on this model are not trained, in that way, the output points to nothing.
"""
import numpy as np

class LongShortTermMemory():
    def __init__(self):
        self.longTermMemory = 2
        self.shortTermMemory = 1
        # Initialize weights randomly
        self.W1stm = np.random.randn()
        self.W1input = np.random.randn()
        self.b1 = np.random.randn()  # bias
        self.W2stm = np.random.randn()
        self.W2input = np.random.randn()
        self.b2 = np.random.randn()
        self.W3stm = np.random.randn()
        self.W3input = np.random.randn()
        self.b3 = np.random.randn()
        self.W4stm = np.random.randn()
        self.W4input = np.random.randn()
        self.b4 = np.random.randn()

    def sigmoid(self, x):
        """
        Sigmoid activation function
        """
        return 1/(1+np.exp(-x))
    
    def tanH(self, x):
        """
        TanH activation function
        """
        numerator = np.e**x - np.e**(-x)
        denominator = np.e**x + np.e**(-x)
        return numerator / denominator
    
    def forward(self, inputValue):
            # Forget gate
            sum1 = self.shortTermMemory * self.W1stm + inputValue * self.W1input + self.b1
            forget_gate = self.sigmoid(sum1)
            self.longTermMemory *= forget_gate

            # Input gate and candidate
            sum2 = self.shortTermMemory * self.W2stm + inputValue * self.W2input + self.b2
            input_gate = self.sigmoid(sum2)
            
            sum3 = self.shortTermMemory * self.W3stm + inputValue * self.W3input + self.b3
            candidate = self.tanH(sum3)
            
            self.longTermMemory += input_gate * candidate

            # Output gate
            sum4 = self.shortTermMemory * self.W4stm + inputValue * self.W4input + self.b4
            output_gate = self.sigmoid(sum4)
            
            # Update short-term memory (hidden state)
            self.shortTermMemory = output_gate * self.tanH(self.longTermMemory)
            
            return self.shortTermMemory, self.longTermMemory

lstm = LongShortTermMemory()
output = lstm.forward(1)
print(f"Output: {output}")