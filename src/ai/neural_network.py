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
    
def sigmoid(x):
    return 1 / (1 + np.exp(-x))