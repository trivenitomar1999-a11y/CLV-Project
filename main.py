import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import datetime
df=pd.read_csv(r'C:\Users\BabuShivandu\OneDrive - upGrad Education Private Limited\Documents\CLV Project\data\orders.csv')
customers=df.groupby('customer_id')['order_id'].count().reset_index()
customers=customers.rename(columns={'order_id':'count'})
repeat_customer=customers[customers['count']>1]

df_repeated=df[df['customer_id'].isin(repeat_customer['customer_id'])]
df_repeated['Date']=df_repeated['order_date'].str[:10]
df_repeated['order_time']=df_repeated['order_date'].str[11:]
df_repeated['Date']=pd.to_datetime(df_repeated['Date'])
recency_date='2026-06-01'
df_repeated_recency=df_repeated[df_repeated['Date']>='2026-06-01']

repeat_customer_recency=df_repeated_recency['customer_id'].value_counts().reset_index().rename(columns={'count':'Frequency'})
monetary=df_repeated_recency.groupby(['customer_id'])['total_amount'].mean().reset_index()
repeat_customer_recency=repeat_customer_recency.merge(monetary,on='customer_id')
# chatgpt
# 1. Frequency Score
repeat_customer_recency['Frequency_Score'] = np.select(
    [
        repeat_customer_recency['Frequency'] <= 2,
        repeat_customer_recency['Frequency'] == 3,
        repeat_customer_recency['Frequency'] == 4,
        repeat_customer_recency['Frequency'] > 4
    ],
    [1, 2, 3, 4]
)

# 2. Monetary Score
repeat_customer_recency['Monetary_Score'] = np.select(
    [
        repeat_customer_recency['total_amount'] <= 333.47,
        repeat_customer_recency['total_amount'] <= 459.58,
        repeat_customer_recency['total_amount'] <= 625,
        repeat_customer_recency['total_amount'] > 625
    ],
    [1, 2, 3, 4]
)

# 3. Calculate Combined Score
repeat_customer_recency['Customer_Score'] = (
    repeat_customer_recency['Frequency_Score'] +
    repeat_customer_recency['Monetary_Score']
)

# 4. Assign Customer Labels
repeat_customer_recency['Customer_Type'] = np.select(
    [
        repeat_customer_recency['Customer_Score'] >= 7,
        repeat_customer_recency['Customer_Score'] >= 5,
        repeat_customer_recency['Customer_Score'] >= 3
    ],
    ['Platinum', 'Gold', 'Silver'],
    default='Simple'
)
# repeat_customer_recency=repeat_customer_recency.drop('monetary_range',axis=1)

repeat_customer_recency=repeat_customer_recency.drop('customer_id',axis=1)
le=LabelEncoder()
repeat_customer_recency['Customer_Type']=le.fit_transform(repeat_customer_recency['Customer_Type'])
print(repeat_customer_recency)
X=pd.DataFrame({'Customer_Score':repeat_customer_recency.iloc[:,4]})
y=repeat_customer_recency.iloc[:,5]
dt=DecisionTreeClassifier()
dt.fit(X,y)
# Save model
joblib.dump(dt, 'ml_model.pkl')

print("Model saved successfully!")