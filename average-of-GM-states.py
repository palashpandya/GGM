import numpy as np
import functools as ft

# from qutip import hilbert_dist
# from scipy import optimize, io, linalg
import time
from  os import path
import configparser
from scipy import io
from functions import hs_distance,make_density,calculateGGM


if __name__ == '__main__':
    config = configparser.ConfigParser()
    config.read('config.ini')
    inpFile = config['DEFAULT']['inputState']
    outFile = config['DEFAULT']['outputState']
    outFile2 = config['DEFAULT']['outputStatistics']
    dim_list = np.fromstring(config['DEFAULT']['dimList'], dtype=int, sep=' ')

    dim_list2 = np.array([2, 2, 2])
    if path.exists(inpFile):
        rho = io.mmread(inpFile)
    else:
        print("ERROR: Unable to find the input matrix. Check the name supplied in the config.")
        exit(0)
    count = 1
    # avg = []
    start = time.time()
    avg = make_density(calculateGGM(rho, dim_list)[1])

    while count<10000:
        np.random.seed(count)
        avg += make_density(calculateGGM(rho, dim_list)[1])
        count += 1
        if count % 100 == 0:
            print(count)
            avg /= avg.trace()
    avg /= avg.trace()
    io.mmwrite('average-gm.mtx', avg)
    print(avg.trace())
    stop = time.time()
    print(hs_distance(rho,avg))
    print("Total time: ", stop - start)
    print("Avg. time per iteration: ", (stop - start) / count)