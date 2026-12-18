#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np
import sklearn.metrics as metrics
import sklearn.ensemble as ensemble
from sklearn.model_selection import GridSearchCV, train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.formula.api import ols

data = pd.read_csv('loan1_org_basic.csv')
print(data.head())
print(data.flag.value_counts())
print(data.income.describe())

data['age_st'] = StandardScaler().fit_transform(data[['age']])
data['age_st_abs'] = np.abs(data[['age_st']])

data['income_st'] = StandardScaler().fit_transform(data[['income']])
data['income_st_abs'] = np.abs(data[['income_st']])

print(data.income_st.groupby(data.flag).describe())
print(data.income_st_abs.groupby(data.flag).describe())
print(data.income.describe())

data.income.hist()
plt.show()

lm_m = ols('income ~ age + C(edu) + C(city_level) + C(gender)', data=data).fit()
print(lm_m.summary())

data['income_resid'] = lm_m.resid
data['income__resid_st'] = StandardScaler().fit_transform(data[['income_resid']])
data['income__resid_st_abs'] = np.abs(data[['income__resid_st']])

print(data.income_resid.groupby(data.flag).describe())
print(data.income__resid_st.groupby(data.flag).describe())

from matplotlib import rcParams
rcParams['figure.figsize'] = (5, 5)
rcParams['figure.dpi'] = 100
rcParams['lines.linewidth'] = 2
rcParams['axes.grid'] = True
rcParams['axes.facecolor'] = '#eeeeee'
rcParams['font.size'] = 14
rcParams['patch.edgecolor'] = 'none'
plt.rcParams['font.sans-serif'] = ['simhei']
plt.rcParams['axes.unicode_minus'] = False

print(data.age_st.groupby(data.flag).describe())
print(data.age_st_abs.groupby(data.flag).describe())
print(data.income_st.groupby(data.flag).describe())
print(data.income_st_abs.groupby(data.flag).describe())
print(data.income_resid.groupby(data.flag).describe())
print(data.income__resid_st.groupby(data.flag).describe())
print(data.income__resid_st_abs.groupby(data.flag).describe())

sns.boxplot(x='flag', y='income_resid', data=data)
plt.show()


# In[ ]:




