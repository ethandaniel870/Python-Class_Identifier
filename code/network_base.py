import random as r
import math as m
from data import Y
import numpy as np
import matplotlib.pyplot as plt

r.seed(10)

# Define neuron layer
class Neuron_layer():
    def __init__(self, current_layer, output_layer):
        self.neurons = current_layer
        self.outputs = output_layer
        self.weights = []
        self.output_list = []
        self.opt_iter = 0 # counter for cycling parameters
                          # to randomize
        for weight_list in range(0,self.outputs):
            temp_list = []
            for item in range(0,self.neurons):
                temp_list.append(r.random())
            self.weights.append(temp_list)
        self.biases = []
        for bias in range(0,self.outputs):
            self.biases.append(r.random())
        self.old_weights = []
        self.old_biases = []

    def forward(self,inputs):
        outputs = []

        for output in range(0,self.outputs): # go thru each output neuron
            value = 0
            for weight in range(self.neurons): # go thru each weight in a neuron

                value += inputs[weight] * self.weights[output][weight]
            value += self.biases[output]
            outputs.append(value)
        self.output_list = outputs
        # return a list of outputs

    def rectActivation(self):
        for idx in range(0,len(self.output_list)):
            if (self.output_list[idx] <= 0): self.output_list[idx] = 0

    def softmaxActivation(self): 
    # convert the output to a sum of probabilities
        expon = [m.exp(x) for x in self.output_list]
        out_sum = sum(expon)

        for idx in range(0,len(self.output_list)):
            self.output_list[idx] = expon[idx] / out_sum

    def randomOptimization(self):
        # If iteration is too big, set to 0
        # Since self.weights changes size per layer,
        # this block has to be in the beginning
        if (self.opt_iter > len(self.weights)-1):
            self.opt_iter = 0

        # Save last iteration
        self.old_weights = [row.copy() for row in self.weights] 
        self.old_biases = self.biases.copy()

        for weight in range(0, len(self.weights[self.opt_iter])):
            self.weights[self.opt_iter][weight] += LEARNRATE * r.uniform(-1,1)
            # Set weight max to 1
            if self.weights[self.opt_iter][weight] > 1: 
                self.weights[self.opt_iter][weight] = 1
        self.biases[self.opt_iter] += LEARNRATE * r.uniform(-1,1)
        # Set bias max to 1
        if self.biases[self.opt_iter] > 1:
            self.biases[self.opt_iter] = 1
        self.opt_iter += 1
        

    def findError(self, exp_vect):
        # apply mean squared error
        error = 0
        for idx in range(0,len(self.output_list)):
            # predicted - actual
            error += (self.output_list[idx]-exp_vect[idx]) ** 2
        return error

    def decideOptimize(self, old_error, new_error):
        if new_error >= old_error:
            # If changes made error worse, undo them
            self.weights = [row.copy() for row in self.old_weights]
            self.biases = self.old_biases.copy()

def runForwards(point):
    input_layer.forward(point)
    input_layer.rectActivation()
    layer1.forward(input_layer.output_list)
    layer1.rectActivation()
    layer2.forward(layer1.output_list)
    layer2.rectActivation()
    output_layer.forward(layer2.output_list)
    output_layer.softmaxActivation()

def optimize():
    input_layer.randomOptimization()
    layer1.randomOptimization()
    layer2.randomOptimization()
    output_layer.randomOptimization()

def decideOptimize(old, new):
    input_layer.decideOptimize(old, new)
    layer1.decideOptimize(old, new)
    layer2.decideOptimize(old, new)
    output_layer.decideOptimize(old, new)

def calcTotalError():
    error = 0
    for idx, data_point in enumerate(point):
        # Run for each point
        runForwards(data_point)
        # Add error for each point
        error += output_layer.findError(des_out[idx])
    return error

# Instantialize neuron layers
input_layer = Neuron_layer(2,3) # 2 inputs, 3 outputs into first layer
layer1 = Neuron_layer(3,4)
layer2 = Neuron_layer(4,3)
output_layer = Neuron_layer(3,2) # 3 inputs, 2 final outputs

# Input (x,y) coordinate, output class 0 or 1

# Clean inputs
Y_OLD = [row.copy() for row in Y] # For graphing neural network
Y_UNDELETED = [row.copy() for row in Y] # For graphing original

r.shuffle(Y)
point = []
des_out = []
for subset in range(0,len(Y)):
    # subset is (x,y,Z) where Z = desired out
    temp_list = []
    temp_list.append(Y[subset][0])
    temp_list.append(Y[subset][1])
    point.append(temp_list)
    if Y[subset][2] == 0:     # Define class 0 as [0,1]
        des_out.append([0,1])
    elif Y[subset][2] == 1:
        des_out.append([1,0])

LEARNRATE = 0.008
MAXERROR = 0.000001 # Arbitrary constant error value
old_error = 1
new_error = 1
MAXTRIES = 1000000
tries = 0

while ((new_error > MAXERROR) and (tries < MAXTRIES)):
    # Run and get cumulative error
    old_error = calcTotalError()
    # Change weights, biases, and rerun error
    optimize()
    new_error = calcTotalError()
    decideOptimize(old_error, new_error)

    if new_error > old_error: new_error = old_error

    tries += 1
    if tries % 100 == 0:
        print(f"Error for try {tries} is: {new_error}")

print("Target error achieved. Training complete.")

# Graph
exp_values = []
predictions = [] # This will determine point color


for row in Y_OLD: # References a list [x,y,Z]
    # Move Z values to exp values
    exp_values.append(row[-1])
    del row[-1]
# Y_OLD is now a list of x,y lists: [[x,y], [x,y]...]

# Test all points in Y_OLD and populate predictions
for point in Y_OLD:
    runForwards(point)
    predictions.append(output_layer.output_list[0]) # First index decides the color map

# Lists for certainty graph
all_points = []
all_predictions = []
x_min,x_max = -4,4
y_min,y_max = -13,4
step = 0.5
for x in np.arange(x_min, x_max, step):
    for y in np.arange(y_min, y_max, step):
        all_points.append([x,y])
# Run prediction for each one
counter = 0
for point in all_points:
    counter +=1
    runForwards(point)
    all_predictions.append(output_layer.output_list[0])
    if counter % 100 == 0:
        print(f"Point number {counter}. Stand by.")
print("Finished")
counter = 0

# Plot 1: Expected graph
plt.figure()

for point, color in zip(Y_OLD, exp_values):
    plt.scatter(point[0],point[1],c=color, cmap='viridis',vmin=0, vmax=1)

# Prepare arrays for plot 2
Y_OLD = np.array(Y_OLD)
predictions = np.array(predictions)

# Plot 2: Network predictions
plt.figure()
for point, color in zip(Y_OLD, predictions):
    plt.scatter(point[0],point[1],c=color, cmap='viridis',vmin=0, vmax=1)

# Prepare arrays for plot 3
all_points = np.array(all_points)
all_predictions = np.array(all_predictions)

# Plot 3: Certainty graph
plt.figure()
for point, color in zip(all_points, all_predictions):
    plt.scatter(point[0],point[1],c=color, cmap='viridis',vmin=0, vmax=1)

plt.colorbar()
plt.show()

# Demo/test points
while True:
    print("Type q to exit.")
    unclean_point = (input("Type x,y: "))
    if unclean_point.lower() == 'q':
        break
    test_point = unclean_point.split(',')
    test_point = [float(test_point[0]), float(test_point[1])]
    print(test_point)
    # Test the point in the program
    runForwards(test_point)
    tested_output = output_layer.output_list
    # Calculate percent certainty
    certainty = max(tested_output) * 100
    if tested_output[0] < tested_output[1]: # i.e., [0,1]
        print(f"The program determined class 0 with {certainty} percent certainty.")
    elif tested_output[0] == tested_output[1]: # i.e., [0.5,0.5]
        print("50/50. The program is guessing.")
    else: print(f"The program determined class 1 with {certainty} percent certainty.")

print("Program terminated.")