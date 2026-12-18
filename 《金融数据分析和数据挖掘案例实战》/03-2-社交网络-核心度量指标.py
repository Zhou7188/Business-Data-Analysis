#!/usr/bin/env python
# coding: utf-8

# In[6]:


import networkx as nx
import matplotlib.pyplot as plt

G = nx.Graph()

nodes = ['1', '2', '3', '4', '5', '6', '7']

G.add_nodes_from(nodes)

nx.draw_networkx(
    G,
    node_color='g',
    with_labels=True,
    font_color='w',
    font_size=8,
    node_size=200,
)
plt.show()

edges = [
    ('1', '2', 1), ('1', '6', 1), ('1', '7', 1), ('2', '3', 1), ('3', '4', 1),
    ('4', '5', 1), ('4', '7', 1), ('5', '6', 1), ('6', '7', 1), ('7', '5', 1),
]

G = nx.DiGraph()
G.add_nodes_from(nodes)
G.add_weighted_edges_from(edges)
nx.draw_networkx(
    G,
    node_color='g',
    with_labels=True,
    font_color='w',
    font_size=8,
    node_size=200,
)
plt.show()

nx.degree(G)
G.out_degree(G)
G.in_degree(G)


# In[7]:


import networkx as nx
import matplotlib.pyplot as plt

G.clear()

G = nx.Graph()

nodes = ['A', 'B', 'C', 'D', 'E', 'F']

G.add_nodes_from(nodes)

nx.draw_networkx(
    G,
    node_color='g',
    with_labels=True,
    font_color='w',
    font_size=8,
    node_size=200,
)
plt.show()

edges = [
    ('A', 'B', 1), ('A', 'C', 1), ('A', 'D', 1), ('A', 'E', 1), ('A', 'F', 1),
]

G.add_weighted_edges_from(edges)
nx.draw_networkx(
    G,
    node_color='g',
    with_labels=True,
    font_color='w',
    font_size=8,
    node_size=200,
)
plt.show()

nx.degree_centrality(G)
nx.closeness_centrality(G)
nx.betweenness_centrality(G)
nx.eigenvector_centrality(G)


# In[ ]:





# In[ ]:




