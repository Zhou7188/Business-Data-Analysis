#!/usr/bin/env python
# coding: utf-8

# In[4]:


import pandas as pd
import numpy as np
import os
import networkx as nx
import community

Original_data = pd.read_csv('.data/Archive-社交网络-交易对手明细汇总.csv', index_col=0, header=0)
print(Original_data.head(10))

Original_data.drop(
    [
        "统计日期",
        "近六个月转入次数",
        "近六个月转入金额",
        "近六个月转出次数",
        "近六个月转出金额",
        "近六个月交易次数",
        "近六个月交易金额",
        "近六个月交易月份数",
        "近六个月月均交易次数",
        "近六个月月均交易金额",
        "近六个月笔均交易金额",
        "近六个月单笔最大交易金额",
        "近六个月单笔最小交易金额",
    ],
    inplace=True,
    axis=1,
)
print(Original_data.head(10))

G = nx.from_pandas_edgelist(Original_data, "源客户号", "目标客户号", edge_attr=True)
print(G)

partition = community.best_partition(G)
print(partition)

print(len(set(partition.values())))

import community as community_louvain
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import networkx as nx

cmap = cm.get_cmap('viridis', max(partition.values()) + 1)
pos = nx.spring_layout(G)
plt.figure(figsize=(15, 10))
nx.draw_networkx_nodes(
    G,
    pos,
    partition.keys(),
    node_size=40,
    cmap=cmap,
    node_color=list(partition.values()),
)
nx.draw_networkx_edges(G, pos, alpha=0.5)
plt.show()


# In[ ]:





# In[ ]:




