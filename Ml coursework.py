import numpy as np
import pytest
import random
from matplotlib import pyplot as plt

def syntheticY(n):
    """
    Synthetic rank-2 n x n matrix
    """
    U = np.vstack((np.arange(n)/n, (1-np.arange(n)/n)**2)).T
    W = np.vstack((np.arange(n)/n, (1-np.arange(n)/n)**2)).T
    return U @ W.T

def bernoulli(n,p):
    """
    Bernoulli sampling.
    Produces a set of index pairs I = {(i1,i2)} where
    i1,i2 = 0,...,n-1, and each pair is sampled with 
    probability p
    """
    I1, I2 = np.meshgrid(np.arange(n), np.arange(n))
    I1 = I1.flatten()
    I2 = I2.flatten()
    I = []
    for i1,i2 in zip(I1,I2):
        if (np.random.rand()<p):
            I.append([i1,i2])
    return np.array(I)

def Loss(U,W,Y,I):
    """
    Loss function (2), where 
    U, W are n x r factor matrices,
    Y is a n x n data matrix, 
    and I is a m x 2 matrix of index pairs
    """
    L = 0
    for i1,i2 in I:
        L = L + (U[i1] @ W[i2] - Y[i1,i2])**2
    return L / I.shape[0]

def initial(n,r):
    """
    Initial guess of the matrix factors
    """
    U0 = np.vstack((np.identity(r), np.zeros((n-r,r))))
    W0 = np.vstack((np.identity(r), np.zeros((n-r,r))))
    return U0, W0

def pointwise_gradient(U, W, Y, i1, i2):
    vu = 2 * (U[i1, :] @ W[i2, :].T - Y[i1, i2]) * W[i2, :] # calculates vu and vw using the given formula 
    vw = 2 * (U[i1, :] @ W[i2, :].T - Y[i1, i2]) * U[i1, :] #
    return vu, vw

def full_gradient(U, W, Y, I):
    Gu = np.zeros_like(U) # Creates an all 0 nxr matrix for Gu and Gw
    Gw = np.zeros_like(W)
    m = I.shape[0] # Creates a variable for the value m in the pseudo code
    for i, j in I:
        vu, vw = pointwise_gradient(U, W, Y, i, j) # Calculates the values of vu and vw for the given values for i1=i and i2=j
        Gu[i, :] = Gu[i, :] + vu # Adds the row vu to the matrix Gu
        Gw[j, :] = Gw[j, :] + vw # Adds the column vw to the matrix Gw
    Gu, Gw = Gu/m, Gw/m # Calculates the final value of Gu and Gw
    return Gu, Gw

def _gd(U0, W0, Y, I, Itest, t=1, eps=1e-6, K=100): # This is a modified version of gd which returns the minimum loss
    U, W = U0, W0
    g = []
    for k in range(K):
        L = Loss(U, W, Y, Itest)
        if L < eps or L > 1e10:
            break
        g.append(L)
        Gu, Gw = full_gradient(U, W, Y, I)
        U, W = U - t*Gu, W - t*Gw
    return min(g)

data = np.load("CW.npz") # Loads our image into matrix form
Y = data["Y"]            #

mu = 20
q = 72                   # Defines our new variables the same as before but with different condition
U0, W0 = initial(q, 4)   #
Iext = bernoulli(q, 1/3) #
np.random.shuffle(Iext)  #
Itest = Iext[:mu]        #
I = Iext[mu:]            #


def gd_(U0, W0, Y, I, Itest, t=1, eps=1e-6, K=100): # Another version of the function gd which returns the number of iterations and the relative error for testing
    U, W = U0, W0
    n = 0
    for k in range(K):
        if Loss(U, W, Y, Itest) < eps:
            break
        n += 1
        Gu, Gw = full_gradient(U, W, Y, I)
        U, W = U - t*Gu, W - t*Gw
    e = np.linalg.norm((U @ W.T - Y), ord = "fro")/np.linalg.norm(Y, ord = "fro")
    return n, e

a = [] # Creates an array to store the values for the number of iterations for the run
error = [] # Creates an array to store the relative error for each run 
for i in range(15): # Runs the function multiple times so we can look at the spread of the values for number of iterations and error
    U0, W0 = initial(q, 4)  
    Iext = bernoulli(q, 1/3)
    np.random.shuffle(Iext)  
    Itest = Iext[:mu]        
    I = Iext[mu:]      
    op = gd_(U0, W0, Y, I, Itest, 16, eps = 0.007, K = 10000) # Finds the number of iterations and relative error for our variables and then stores them
    a.append(op[0])                                         #
    error.append(op[1])                                     #
    
print(a)                     # Outputs our results as well as the mean, max and min values
print(sum(a)/len(a))         #
print(max(a))                #
print(min(a))                #
                             #
print(error)                 #
print(sum(error)/len(error)) #
print(max(error))            # 
print(min(error))            #
