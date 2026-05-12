import numpy as np

class NeuralNetwork:
    def __init__(self, weight1=np.zeros((5, 5)), bias1=np.zeros(5), weight2=np.zeros((3, 5)), bias2=np.zeros(3)):
        self.input_size = 5  # Number of sensor inputs
        self.hidden_size = 5  # Number of neurons in the hidden layer
        self.output_size = 3  # Number of outputs: left, straight, right

        self.weight1 = weight1
        self.bias1 = bias1
        self.weight2 = weight2
        self.bias2 = bias2

    def do_something(self, inputs):
        """
        Perform a forward pass through the neural network.
        inputs: numpy array of size 5 representing sensor inputs
        returns: numpy array of size 3 representing output activations (left, straight, right)
        """
        hidden_neurons = sigmoid(self.weight1 @ inputs + self.bias1)
        output = sigmoid(self.weight2 @ hidden_neurons + self.bias2)

        return output
    
    def get_dna(self):
        dna_w1 = self.weight1.flatten()
        dna_b1 = self.bias1.flatten()
        dna_w2 = self.weight2.flatten()
        dna_b2 = self.bias2.flatten()

        return np.concatenate((dna_w1, dna_b1, dna_w2, dna_b2))
    
    def set_dna(self, dna: np.ndarray):
        size_w1 = self.weight1.size
        size_b1 = self.bias1.size
        size_w2 = self.weight2.size
        size_b2 = self.bias2.size

        starts = 0
        self.weight1 = dna[0: size_w1].reshape(self.weight1.shape)
        starts += size_w1
        self.bias1 = dna[starts: starts + size_b1].reshape(self.bias1.shape)
        starts += size_b1
        self.weight2 = dna[starts: starts + size_w2].reshape(self.weight2.shape)
        starts += size_w2
        self.bias2 = dna[starts: starts + size_b2].reshape(self.bias2.shape)

    
def sigmoid(x):
    return 1 / (1 + np.exp(-x))