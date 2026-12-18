#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd

dat = pd.read_csv('creditdata_small.csv')
dat = dat.set_index('ID')
dat = dat.loc[:, ~dat.columns.duplicated()]
dat = dat.loc[~dat.index.duplicated(), :]

dtypes_dict = {
    'str': ['GENDER', 'FLAG_OWN_CAR', 'HOUSING_TYPE', 'FLAG_OWN_REALTY', 'EDULEVEL', 'MARRIAGE'],
    'float': [i for i in dat.columns if i not in ['GENDER', 'FLAG_OWN_CAR', 'HOUSING_TYPE', 'FLAG_OWN_REALTY', 'EDULEVEL', 'MARRIAGE']]
}
for i in dtypes_dict['str']:
    dat[i] = dat[i].astype('str')
for i in dtypes_dict['float']:
    dat[i] = dat[i].astype('float')

import toad
print(toad.detect(dat).T)

import numpy as np
dat['DAYS_EMPLOYED'] = dat['DAYS_EMPLOYED'].map(lambda x: np.nan if x < 0 else x)

missing_values_num = [np.nan, np.inf, -np.inf]
missing_values_obj = [np.nan, 'nan', '', 'special', 'missing']
dat = pd.concat(
    [dat.select_dtypes(include='number').replace(missing_values_num, np.nan),
     dat.select_dtypes(exclude='number').replace(missing_values_obj, 'missing')],
    axis=1
)

print(dat.TARGET)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    dat.drop('TARGET', axis=1), dat.TARGET, test_size=0.33, random_state=1223, stratify=dat.TARGET
)

X_train_tmp1 = toad.selection.drop_empty(X_train, threshold=0.9)
X_train_tmp2 = toad.selection.drop_var(X_train_tmp1, threshold=0)
X_train_1 = toad.selection.drop_iv(X_train_tmp1, y_train, threshold=0.02)
X_test_1 = X_test[X_train_1.columns]

bins = toad.transform.Combiner()
print(bins.fit(X_train_1, y_train, method='dt', n_bins=5, min_samples=0.05))

from toad.plot import  bin_plot,badrate_plot
bin_plot(bins.transform(X_train_1),x='Age',target=y_train)

rule = {'Age':[36.5, 51.5, 57.5]}
bins.update(rule)
bin_plot(bins.transform(X_train_1,labels=True),x='Age',target=y_train)

woe = toad.transform.WOETransformer()
X_train_woe = woe.fit_transform(bins.transform(X_train_1), y_train)
X_test_woe = woe.transform(bins.transform(X_test_1))

X_train_woe_1=toad.selection.drop_corr(X_train_woe,y_train,threshold=0.7)
X_test_woe_1=X_test_woe[X_train_woe_1.columns]

X_train_woe_2 = toad.selection.stepwise(X_train_woe_1,y_train, 
	direction = 'both', criterion = 'aic')
X_test_woe_2 = X_test_woe_1[X_train_woe_2.columns]

from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train_woe_2,y_train)

toad.selection.VIF(X_train_woe_2)

toad.metrics.PSI(X_train_woe_2, X_test_woe_2)

import sklearn.metrics as metrics
fpr_train, tpr_train, _ = metrics.roc_curve(y_train, model.predict_proba(X_train_woe_2)[:,1])
fpr_test, tpr_test, _ = metrics.roc_curve(y_test, model.predict_proba(X_test_woe_2)[:,1])

from matplotlib import pyplot as plt  
plt.plot(fpr_train,tpr_train,label = 'train LR:AUC = %0.2f'% metrics.auc(fpr_train, tpr_train)) 
plt.plot(fpr_test,tpr_test,label = 'test LR:AUC = %0.2f'% metrics.auc(fpr_test, tpr_test)) 
plt.plot([0,1],[0,1],'k--')  
plt.xlabel('False positive rate')  
plt.ylabel('True positive rate')  
plt.title('ROC Curve')  
plt.legend(loc = 'best') 

th_tr=[i/len(tpr_train) for i in range(len(tpr_train))]
th_te=[i/len(tpr_test) for i in range(len(tpr_test))]
plt.plot(th_tr,tpr_train) 
plt.plot(th_tr,fpr_train)
plt.plot(th_te,tpr_test) 
plt.plot(th_te,fpr_test)
plt.plot(th_tr,abs(fpr_train-tpr_train),label = 'train ks = %.4f'%max(abs(fpr_train-tpr_train))) 
plt.plot(th_te,abs(fpr_test-tpr_test),label = 'test  ks = %.4f'%max(abs(fpr_test-tpr_test))) 
plt.xlabel('Population')  
plt.ylabel('Bad/Good Cumsum Population%')  
plt.title('KS Curve')  
plt.legend(loc = 'best') 

card = toad.ScoreCard(
    combiner = bins,
    transer = woe,
    base_score = 600,
    base_odds = 35,
    pdo = 50,
)
card.fit(X_train_woe_2,y_train)
sc=card.export(to_frame=True)
sc.head(10)

X_train_woe_2['score']=card.predict(X_train_woe_2)
X_test_woe_2['score']=card.predict(X_test_woe_2)

scorepf=toad.metrics.KS_bucket(X_train_woe_2['score'], y_train, bucket=10, method = 'quantile')

print(scorepf)


# In[ ]:




