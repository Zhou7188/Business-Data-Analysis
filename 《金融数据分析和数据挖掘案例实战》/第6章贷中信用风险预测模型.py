#!/usr/bin/env python
# coding: utf-8

# In[4]:


import pandas as pd
import numpy as np
import sklearn.metrics as metrics
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

Bal = pd.read_csv('CreditBalance.csv')
Label = pd.read_csv('label.csv')
print(Bal.query('Account_ID==41'))


def PaymentVar(Balance):
    Bal = Balance.copy()
    VarSet = {}

    Bal['Pay_Ratio'] = Bal['Payment'] / Bal['Balance'].map(lambda x: np.nan if x <= 0 else x)

    VarSet['Pay_Ratio_AVG_AMT'] = Bal.groupby(['Cust_ID']).Pay_Ratio.mean().rename('Pay_Ratio_AVG_AMT')
    VarSet['Pay_Ratio_MAX_AMT'] = Bal.groupby(['Cust_ID']).Pay_Ratio.max().rename('Pay_Ratio_MAX_AMT')
    VarSet['Pay_Ratio_MIN_AMT'] = Bal.groupby(['Cust_ID']).Pay_Ratio.min().rename('Pay_Ratio_MIN_AMT')

    VarSet['Pay_Ratio_AVG_AMT_ACC'] = Bal.groupby(['Cust_ID', 'Account_ID']).Pay_Ratio.mean().groupby('Cust_ID').mean().rename('Pay_Ratio_AVG_AMT_ACC')
    VarSet['Pay_Ratio_MAX_AMT_ACC'] = Bal.groupby(['Cust_ID', 'Account_ID']).Pay_Ratio.mean().groupby('Cust_ID').max().rename('Pay_Ratio_MAX_AMT_ACC')
    VarSet['Pay_Ratio_MIN_AMT_ACC'] = Bal.groupby(['Cust_ID', 'Account_ID']).Pay_Ratio.mean().groupby('Cust_ID').min().rename('Pay_Ratio_MIN_AMT_ACC')

    Bal['Pay_Flag'] = Bal.apply(lambda x: 0 if x['Payment'] == 0 and x['Balance'] > 0 else 1, 1)
    VarSet['Pay_Ratio_Count'] = Bal.groupby(['Cust_ID']).Pay_Flag.mean().rename('Pay_Ratio_Count')

    VarSet['Pay_Ratio_Count_AVG_ACC'] = Bal.groupby(['Cust_ID', 'Account_ID']).Pay_Flag.mean().groupby('Cust_ID').mean().rename('Pay_Ratio_Count_AVG_ACC')
    VarSet['Pay_Ratio_Count_MAX_ACC'] = Bal.groupby(['Cust_ID', 'Account_ID']).Pay_Flag.mean().groupby('Cust_ID').max().rename('Pay_Ratio_Count_MAX_ACC')
    VarSet['Pay_Ratio_Count_MIN_ACC'] = Bal.groupby(['Cust_ID', 'Account_ID']).Pay_Flag.mean().groupby('Cust_ID').min().rename('Pay_Ratio_Count_MIN_ACC')

    return VarSet


def DelqVar(Balance):
    Bal = Balance.copy()
    VarSet = {}

    VarSet['Delq1_Count'] = Bal.groupby(['Cust_ID']).Delq1.sum().rename('Delq1_Count')
    VarSet['Delq2_Count'] = Bal.groupby(['Cust_ID']).Delq2.sum().rename('Delq2_Count')
    VarSet['Delq3_Count'] = Bal.groupby(['Cust_ID']).Delq3.sum().rename('Delq3_Count')

    VarSet['Delq1_Percent'] = Bal.groupby(['Cust_ID']).Delq1.mean().rename('Delq1_Percent')
    VarSet['Delq2_Percent'] = Bal.groupby(['Cust_ID']).Delq2.mean().rename('Delq2_Percent')
    VarSet['Delq3_Percent'] = Bal.groupby(['Cust_ID']).Delq3.mean().rename('Delq3_Percent')

    VarSet['Delq_Status'] = pd.concat(VarSet, axis=1).apply(
        lambda x: 3 if x['Delq3_Percent'] > 0 else (
            2 if x['Delq2_Percent'] > 0 else (
                1 if x['Delq1_Percent'] > 0 else 0)
        ), 1
    )

    VarSet['Delq1_Count_ACC'] = Bal.groupby(['Cust_ID', 'Account_ID']).Delq1.max().groupby('Cust_ID').sum().rename('Delq1_Count_ACC')
    VarSet['Delq2_Count_ACC'] = Bal.groupby(['Cust_ID', 'Account_ID']).Delq2.max().groupby('Cust_ID').sum().rename('Delq2_Count_ACC')
    VarSet['Delq3_Count_ACC'] = Bal.groupby(['Cust_ID', 'Account_ID']).Delq3.max().groupby('Cust_ID').sum().rename('Delq3_Count_ACC')

    return VarSet


def UseVar(BalanceWithLimit):
    Bal = BalanceWithLimit.copy()

    Bal['Balance'] = Bal['Balance'].map(lambda x: 0 if x < 0 else x)
    Bal['BillUseRate'] = Bal['Balance'] / Bal['Credit_Limit']
    Bal['SpendUseRate'] = Bal['Spend'] / Bal['Credit_Limit']

    VarSet = {}

    VarSet['BillUseRate_AVG'] = Bal.groupby(['Cust_ID']).BillUseRate.mean().rename('BillUseRate_AVG')
    VarSet['BillUseRate_MAX'] = Bal.groupby(['Cust_ID']).BillUseRate.max().rename('BillUseRate_MAX')
    VarSet['BillUseRate_MIN'] = Bal.groupby(['Cust_ID']).BillUseRate.min().rename('BillUseRate_MIN')

    VarSet['SpendUseRate_AVG'] = Bal.groupby(['Cust_ID']).SpendUseRate.mean().rename('SpendUseRate_AVG')
    VarSet['SpendUseRate_MAX'] = Bal.groupby(['Cust_ID']).SpendUseRate.max().rename('SpendUseRate_MAX')
    VarSet['SpendUseRate_MIN'] = Bal.groupby(['Cust_ID']).SpendUseRate.min().rename('SpendUseRate_MIN')

    BillUseRate_Acc = Bal.groupby(['Cust_ID', 'Account_ID']).BillUseRate.mean()
    VarSet['BillUseRate_AVG_ACC'] = BillUseRate_Acc.groupby('Cust_ID').mean().rename('BillUseRate_AVG_ACC')
    VarSet['BillUseRate_MAX_ACC'] = BillUseRate_Acc.groupby('Cust_ID').max().rename('BillUseRate_MAX_ACC')
    VarSet['BillUseRate_MIN_ACC'] = BillUseRate_Acc.groupby('Cust_ID').min().rename('BillUseRate_MIN_ACC')

    SpendUseRate_Acc = Bal.groupby(['Cust_ID', 'Account_ID']).SpendUseRate.mean()
    VarSet['SpendUseRate_AVG_ACC'] = SpendUseRate_Acc.groupby('Cust_ID').mean().rename('SpendUseRate_AVG_ACC')
    VarSet['SpendUseRate_MAX_ACC'] = SpendUseRate_Acc.groupby('Cust_ID').max().rename('SpendUseRate_MAX_ACC')
    VarSet['SpendUseRate_MIN_ACC'] = SpendUseRate_Acc.groupby('Cust_ID').min().rename('SpendUseRate_MIN_ACC')

    VarSet['NumAcc_HighBillUseRate'] = BillUseRate_Acc.map(lambda x: 1 if x > 0.75 else 0).groupby('Cust_ID').sum().rename('NumAcc_HighBillUseRate')
    VarSet['NumAcc_HighSpendUseRate'] = SpendUseRate_Acc.map(lambda x: 1 if x > 0.75 else 0).groupby('Cust_ID').sum().rename('NumAcc_HighSpendUseRate')

    VarSet['NumAcc_LowBillUseRate'] = BillUseRate_Acc.map(lambda x: 1 if x < 0.5 else 0).groupby('Cust_ID').sum().rename('NumAcc_LowBillUseRate')
    VarSet['NumAcc_LowSpendUseRate'] = SpendUseRate_Acc.map(lambda x: 1 if x < 0.5 else 0).groupby('Cust_ID').sum().rename('NumAcc_LowSpendUseRate')

    BillUseRate_Trend_ACC = Bal.set_index(['Cust_ID', 'Account_ID']).query('Period==12').BillUseRate / Bal.groupby(['Cust_ID', 'Account_ID']).BillUseRate.mean()
    VarSet['BillUseRate_Trend_MAX_ACC'] = BillUseRate_Trend_ACC.groupby('Cust_ID').max().rename('BillUseRate_Trend_MAX_ACC')
    VarSet['BillUseRate_Trend_AVG_ACC'] = BillUseRate_Trend_ACC.groupby('Cust_ID').mean().rename('BillUseRate_Trend_AVG_ACC')

    SpendUseRate_Trend_ACC = Bal.set_index(['Cust_ID', 'Account_ID']).query('Period==12').SpendUseRate / Bal.groupby(['Cust_ID', 'Account_ID']).SpendUseRate.mean()
    VarSet['SpendUseRate_Trend_MAX_ACC'] = SpendUseRate_Trend_ACC.groupby('Cust_ID').max().rename('SpendUseRate_Trend_MAX_ACC')
    VarSet['SpendUseRate_Trend_AVG_ACC'] = SpendUseRate_Trend_ACC.groupby('Cust_ID').mean().rename('SpendUseRate_Trend_AVG_ACC')

    BillUseRate_CV_ACC = (Bal.groupby(['Cust_ID', 'Account_ID']).BillUseRate.std() / Bal.groupby(['Cust_ID', 'Account_ID']).BillUseRate.mean()).map(lambda x: 0 if x != x else x)
    VarSet['BillUseRate_CV_AVG_ACC'] = BillUseRate_CV_ACC.groupby('Cust_ID').mean().rename('BillUseRate_CV_AVG_ACC')
    VarSet['BillUseRate_CV_MAX_ACC'] = BillUseRate_CV_ACC.groupby('Cust_ID').max().rename('BillUseRate_CV_MAX_ACC')
    VarSet['BillUseRate_CV_MIN_ACC'] = BillUseRate_CV_ACC.groupby('Cust_ID').min().rename('BillUseRate_CV_MIN_ACC')

    SpendUseRate_CV_ACC = (Bal.groupby(['Cust_ID', 'Account_ID']).SpendUseRate.std() / Bal.groupby(['Cust_ID', 'Account_ID']).SpendUseRate.mean()).map(lambda x: 0 if x != x else x)
    VarSet['SpendUseRate_CV_AVG_ACC'] = SpendUseRate_CV_ACC.groupby('Cust_ID').mean().rename('SpendUseRate_CV_AVG_ACC')
    VarSet['SpendUseRate_CV_AVGAVGMAX_ACC'] = SpendUseRate_CV_ACC.groupby('Cust_ID').max().rename('SpendUseRate_CV_MAX_ACC')
    VarSet['SpendUseRate_CV_MIN_ACC'] = SpendUseRate_CV_ACC.groupby('Cust_ID').min().rename('SpendUseRate_CV_MIN_ACC')

    Bal_CV_ACC = (Bal.groupby(['Cust_ID', 'Account_ID']).Balance.std() / Bal.groupby(['Cust_ID', 'Account_ID']).Balance.mean()).map(lambda x: 0 if x != x else x)
    VarSet['Balance_CV_Avg'] = Bal_CV_ACC.groupby('Cust_ID').mean().rename('Balance_CV_Avg')
    VarSet['Balance_CV_Max'] = Bal_CV_ACC.groupby('Cust_ID').max().rename('Balance_CV_Max')
    VarSet['Balance_CV_Min'] = Bal_CV_ACC.groupby('Cust_ID').min().rename('Balance_CV_Min')

    Spend_CV_ACC = (Bal.groupby(['Cust_ID', 'Account_ID']).Spend.std() / Bal.groupby(['Cust_ID', 'Account_ID']).Spend.mean()).map(lambda x: 0 if x != x else x)
    VarSet['Spend_CV_Avg'] = Bal_CV_ACC.groupby('Cust_ID').mean().rename('Spend_CV_Avg')
    VarSet['Spend_CV_Max'] = Bal_CV_ACC.groupby('Cust_ID').max().rename('Spend_CV_Max')
    VarSet['Spend_CV_Min'] = Bal_CV_ACC.groupby('Cust_ID').min().rename('Spend_CV_Min')

    return VarSet


def AccountInfo(Label):
    lab = Label.copy()
    VarSet = {}

    VarSet['NumAcc'] = lab.groupby('Cust_ID').Account_ID.count().rename('NumAcc')
    VarSet['CreditLimit_SUM'] = lab.groupby('Cust_ID').Credit_Limit.sum().rename('CreditLimit_SUM')
    VarSet['CreditLimit_MAX'] = lab.groupby('Cust_ID').Credit_Limit.max().rename('CreditLimit_MAX')
    VarSet['CreditLimit_MIN'] = lab.groupby('Cust_ID').Credit_Limit.min().rename('CreditLimit_MIN')

    VarSet['Target'] = lab.groupby('Cust_ID').label.max().rename('Target')

    return VarSet


def ABT(Bal, Label):
    AllData = pd.DataFrame()
    Bal_1 = Bal.merge(Label[['Account_ID', 'Credit_Limit']], on='Account_ID')

    PaymentVar_temp = pd.DataFrame()
    DelqVar_temp = pd.DataFrame()
    UseVar_temp = pd.DataFrame()
    AccountInfo_temp = pd.DataFrame()

    for T in [3, 6, 12]:
        PaymentVar_temp = pd.concat([PaymentVar_temp, pd.DataFrame(PaymentVar(Bal[Bal.Period.isin([i for i in range(12, 12 - T, -1)])]))], axis=1)
        PaymentVar_temp.columns = PaymentVar_temp.columns + '_L' + str(T) + 'M'

        DelqVar_temp = pd.concat([DelqVar_temp, pd.DataFrame(DelqVar(Bal[Bal.Period.isin([i for i in range(12, 12 - T, -1)])]))], axis=1)
        DelqVar_temp.columns = DelqVar_temp.columns + '_L' + str(T) + 'M'

        UseVar_temp = pd.concat([UseVar_temp, pd.DataFrame(UseVar(Bal_1[Bal_1.Period.isin([i for i in range(12, 12 - T, -1)])]))], axis=1)
        UseVar_temp.columns = UseVar_temp.columns + '_L' + str(T) + 'M'

        AllData = pd.concat([AllData, PaymentVar_temp, DelqVar_temp, UseVar_temp], axis=1)

    AccountInfo_temp = pd.concat([AccountInfo_temp, pd.DataFrame(AccountInfo(Label))], axis=1)
    AllData = pd.concat([AllData, AccountInfo_temp], axis=1)

    return AllData


Bal = pd.read_csv('CreditBalance.csv')
Label = pd.read_csv('label.csv')
dat = ABT(Bal, Label)

for i in dat.columns:
    dat[i] = dat[i].astype('float')

missing_values_num = [np.nan, np.inf, -np.inf]
missing_values_obj = [np.nan, 'nan', '', 'special', 'missing']
dat = pd.concat(
    [
        dat.select_dtypes(include='number').replace(missing_values_num, -9999),
        dat.select_dtypes(exclude='number').replace(missing_values_obj, 'missing'),
    ], axis=1
)

import toad
print(toad.detect(dat))

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    dat.drop('Target', axis=1),
    dat['Target'],
    test_size=0.33,
    random_state=1234,
    stratify=dat['Target']
)

bins = toad.transform.Combiner()
bins.fit(X_train, y_train, method='dt', n_bins=5, min_samples=0.05)
woe = toad.transform.WOETransformer()
X_train_woe = woe.fit_transform(bins.transform(X_train), y_train)
X_test_woe = woe.transform(bins.transform(X_test))

X_train_woe_1 = toad.selection.drop_corr(X_train_woe, y_train, 0.6)
X_test_woe_1 = X_test_woe[X_train_woe_1.columns]

X_train_woe_2 = toad.selection.stepwise(X_train_woe_1, y_train,
                                        direction='both', criterion='aic')
X_test_woe_2 = X_test_woe_1[X_train_woe_2.columns]

model = LogisticRegression()
model.fit(X_train_woe_2,y_train)
fpr_train, tpr_train,_ = metrics.roc_curve(y_train, model.predict_proba(X_train_woe_2)[:,1])
fpr_test, tpr_test,_ = metrics.roc_curve(y_test, model.predict_proba(X_test_woe_2)[:,1])
plt.plot(fpr_train,tpr_train,label = 'train LR:AUC = %0.2f'% metrics.auc(fpr_train, tpr_train)) 
plt.plot(fpr_test,tpr_test,label = 'test LR:AUC = %0.2f'% metrics.auc(fpr_test, tpr_test)) 
plt.plot([0,1],[0,1],'k--')  
plt.xlabel('False positive rate')  
plt.ylabel('True positive rate')  
plt.title('ROC Curve')  
plt.legend(loc = 'best') 


# In[ ]:




