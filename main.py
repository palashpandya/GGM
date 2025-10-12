# GGM or Generalized Geometric measure for a given state.

import numpy as np
import functools as ft
from scipy import optimize, io, linalg
import time
from  os import path
import configparser
from functions import calculateGGM

if __name__ == '__main__':
    # rho = random_pure_dl([2, 2])
    # rho = make_density(rho)
    config = configparser.ConfigParser()
    config.read('config.ini')
    inpFile = config['DEFAULT']['inputState']
    outFile = config['DEFAULT']['outputState']
    outFile2 = config['DEFAULT']['outputStatistics']
    dim_list = np.fromstring(config['DEFAULT']['dimList'], dtype=int, sep=' ')
    max_iter = int(config['DEFAULT']['maxIterations'])
    max_trials = int(config['DEFAULT']['maxTrials'])
    print(inpFile, outFile, outFile2)
    dim_list2 = np.array([2, 2, 2])
    if path.exists(inpFile):
        rho = io.mmread(inpFile)
    else:
        print("ERROR: Unable to find the input matrix. Check the name supplied in the config.")
        exit(0)

# calculate Geometric measure, which requires optimization over fully separable pure states
start = time.time()
n_iter = 5
for i in range(n_iter):
    test = calculateGGM(rho, dim_list)
    print(test[0])
stop = time.time()
print("Total time: ", stop-start)
print("Avg. time per iteration: ", (stop-start)/n_iter)

# And with the same code we can also calculate Generalized Geometric Measure, by optimizing over all bipartitions
# first fixing the error because of inhomogeneous array
start = time.time()
n_iter = 5
for i in range(n_iter):
    test = calculateGGM(rho, np.array([2,4]))
    print(test[0])
stop = time.time()
print("Total time: ", stop-start)
print("Avg. time per iteration: ", (stop-start)/n_iter)

#io.mmwrite(outFile, css)