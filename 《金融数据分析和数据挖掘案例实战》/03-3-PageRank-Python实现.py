#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np
import random

M = np.array([
    [0, 1/2, 0, 1/2],
    [1/3, 0, 0, 1/3],
    [1/3, 1/2, 0, 0],
    [1/3, 0, 1, 0],
])
print(M)

v = np.array([[1/4], [1/4], [1/4], [1/4]])
print(v)

Mv1 = np.dot(M, v)
print(Mv1)


def MV_computer(N):
    for i in range(N):
        Mv = np.dot(M, v)
        i = i + 1
    return Mv


Result = MV_computer(1000)
print(Result)


def PR_Gdata(N, alpha=0.8):
    G = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            if random.random() < alpha:
                G[i][j] = 1
    return G


G1 = PR_Gdata(10)
print(G1)


def pagerank_GtoM(G1, N):
    M = np.zeros((N, N))
    for i in range(N):
        D_i = sum(G1[i])
        if D_i == 0:
            continue
        for j in range(N):
            M[j][i] = G1[i][j] / D_i
    return M


M1 = pagerank_GtoM(G1, 10)


def PageRank(M, N, T=300, eps=1e-6):
    R = np.ones(N) / N
    for time in range(T):
        R_new = np.dot(M, R)
        if np.linalg.norm(R_new - R) < eps:
            break
        R = R_new.copy()
    return R_new


Result = PageRank(M=M1, N=10)
Result = PageRank(M, 4, T=300, eps=1e-6)
print(Result)


# In[ ]:





# In[ ]:




