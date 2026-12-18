#!/usr/bin/env python
# coding: utf-8

# In[1]:


import networkx as nx
import matplotlib.pyplot as plt

G = nx.Graph()

nodes = ['0', '1', '2', '3', '4', '5', '6', '7', '8']

G.add_nodes_from(nodes)

nx.draw_networkx(
    G,
    node_color='g',
    with_labels=True,
    font_color='w',
    font_size=8,
    node_size=200,)
plt.show()

edges = [
    ('0', '0', 1), ('0', '1', 1), ('0', '5', 1), ('0', '5', 2),
    ('1', '2', 3), ('1', '4', 5), ('2', '1', 7), ('2', '4', 6),
    ('3', '5', 5), ('4', '8', 4), ('6', '7', 1), ('7', '8', 2),
    ('8', '6', 3), ('8', '3', 5),]

G.add_weighted_edges_from(edges)
nx.draw_networkx(
    G,
    node_color='g',
    with_labels=True,
    font_color='w',
    font_size=8,
    node_size=200,)
plt.show()

DG = nx.DiGraph()

DG.add_nodes_from(nodes)

directed_edges = []
for u, v, w in edges:
    directed_edges.append((u, v, w))
    directed_edges.append((v, u, w))
DG.add_weighted_edges_from(directed_edges)

nx.draw_networkx(
    DG,
    node_color='g',
    with_labels=True,
    font_color='w',
    font_size=8,
    node_size=200,
    arrows=True,)
plt.show()


# In[ ]:




