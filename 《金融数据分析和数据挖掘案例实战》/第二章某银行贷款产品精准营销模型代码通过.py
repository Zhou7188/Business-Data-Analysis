#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import os

snd = pd.read_csv("pred0917.csv")
print(snd.describe().T)

snd['avg_balance'] = snd['avg_balance'].fillna(0)
snd['std_balance'] = snd['std_balance'].fillna(0)
snd['cv_balance'] = snd['cv_balance'].fillna(0)
snd['sum_expenditure'] = snd['sum_expenditure'].fillna(0)
snd['sum_income'] = snd['sum_income'].fillna(0)
snd['in_out_ratio'] = snd['in_out_ratio'].fillna(0)

sns.boxplot(x='y', y='cv_balance', data=snd)
plt.show()

def blk(floor, root):
    def f(x):
        if x < floor:
            x = floor
        elif x > root:
            x = root
        return x
    return f

q1 = snd['std_balance'].quantile(0.01)
q99 = snd['std_balance'].quantile(0.99)
blk_tot = blk(floor=q1, root=q99)
snd['std_balance'] = snd['std_balance'].map(blk_tot)

train = snd.sample(frac=0.7, random_state=1234).copy()
test = snd[~ snd.index.isin(train.index)].copy()
print(' 训练集样本量: %i \n 测试集样本量: %i' % (len(train), len(test)))

import statsmodels.formula.api as smf
lg = smf.logit('y ~ avg_balance+cv_balance+sum_expenditure+C(card)', data=train).fit()
print(lg.summary())

train['proba'] = lg.predict(train)
test['proba'] = lg.predict(test)

import sklearn.metrics as metrics
fpr_test, tpr_test, th_test = metrics.roc_curve(test.y, test.proba)
fpr_train, tpr_train, th_train = metrics.roc_curve(train.y, train.proba)

plt.figure(figsize=[3, 3])
plt.plot(fpr_test, tpr_test, 'b--')
plt.plot(fpr_train, tpr_train, 'r-')
plt.title('ROC curve')
plt.show()

print('AUC = %.4f' % metrics.auc(fpr_test, tpr_test))

pred = pd.read_csv("pred0917.csv")
pred['avg_balance'] = pred['avg_balance'].fillna(0)
pred['cv_balance'] = pred['cv_balance'].fillna(0)
pred['sum_expenditure'] = pred['sum_expenditure'].fillna(0)

q1 = pred['cv_balance'].quantile(0.01)
q99 = pred['cv_balance'].quantile(0.99)
blk_tot = blk(floor=q1, root=q99)
pred['cv_balance'] = pred['cv_balance'].map(blk_tot)

q1 = snd['sum_expenditure'].quantile(0.01)
q99 = snd['sum_expenditure'].quantile(0.99)
blk_tot = blk(floor=q1, root=q99)
snd['sum_expenditure'] = snd['sum_expenditure'].map(blk_tot)


# In[ ]:




