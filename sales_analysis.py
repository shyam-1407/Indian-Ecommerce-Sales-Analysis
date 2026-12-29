
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('Data set/ecommerce_sales.csv')

"""Level 1 — Dataset Understanding
1. Import the dataset using Pandas.
2. Display the first 10 records.
3. Display the last 10 records.
4. Find the total number of rows and columns.
5. Display all column names.
6. Display the data types of all columns.
7. Display statistical information about numerical columns.
8. Find the number of unique values in every column."""

print(df)
print('==========Level 1===============')
print(df.head(10))
print(df.tail(10))
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.describe())
print(df.nunique())
"""
Level 2 — Data Cleaning
9. Find missing values in every column.
10. Calculate the percentage of missing values.
11. Find the total number of duplicate records.
12. Remove duplicate records if they exist.
13. Find missing customer ratings and handle them appropriately.
14. Check whether any order IDs are duplicated.
15. Convert order_date into datetime format.
16. Extract year, month and day from order_date.
17. Check unique payment methods and identify inconsistent names.
18. Check for unusual values in quantity, price, discount and delivery days. """

print('=========Level 2================')

print(df.isna().sum())
print(df.isna().mean()*100)
print(df.duplicated().sum())
df = df.drop_duplicates()
df['customer_rating'] = df['customer_rating'].fillna(0)
print(df)

print(df['order_id'].duplicated().sum())

df['order_date'] = pd.to_datetime(df['order_date'],format='mixed')
print(df)
df['year'] = df['order_date'].dt.year
df['month'] = df['order_date'].dt.month
df['day'] = df['order_date'].dt.day

print(df['payment_method'].unique())

print(df[df['quantity'] <= 0])
print(df[(df['customer_rating']<0) | (df['customer_rating']>100)])
print(df[df['unit_price_inr']<=0])
print(df[df['delivery_days'] < 0])
print(df[(df['customer_rating']<1) | (df['customer_rating'] > 5)])

""" Level 3 — Business Analysis
19. Calculate total orders.
20. Calculate total revenue.
21. Calculate total profit.
22. Calculate average order revenue.
23. Find the highest-revenue order.
24. Find the lowest-revenue order.
25. Find the top 5 products by revenue.
26. Find the top 5 products by quantity sold.
27. Find the category with the highest revenue.
28. Find the category with the highest profit.
29. Find the top 5 customers by total spending.
30. Find the state generating the highest revenue.
31. Find the top 10 cities by revenue.
32. Find the most popular payment method.
33. Calculate the average customer rating for each category.
34. Calculate average delivery days for each state.
35. Find the return percentage and identify which category has the highest return rate. """

print('============Level 3================')

print(df['order_id'].nunique())
print(df['revenue_inr'].sum())
print(df['profit_inr'].sum())

avg_ord = df['revenue_inr'].sum()/df['order_id'].nunique()
print(avg_ord.mean())

print(df.loc[df['revenue_inr'].idxmax(),['order_id','product','revenue_inr']])
print(df.loc[df['revenue_inr'].idxmin(),['order_id','product','revenue_inr']])

pro_rev = df.groupby('product')['revenue_inr'].sum()
print(pro_rev.sort_values(ascending=False).head(5))

pro_qua = df.groupby('product')['quantity'].sum()
print(pro_qua.sort_values(ascending=False).head(5))

cat_rev = df.groupby('category')['revenue_inr'].sum().idxmax()
print(cat_rev)

cat_pro = df.groupby('category')['profit_inr'].sum().idxmax()
print(cat_pro)

cus_spe = df.groupby('customer_id')['revenue_inr'].sum()
print(cus_spe.sort_values(ascending=False).head(5))

sta_rev = df.groupby('state')['revenue_inr'].sum()
print(sta_rev.sort_values(ascending=False).head(1))

cit_rev = df.groupby('city')['revenue_inr'].sum()
print(cit_rev.sort_values(ascending=False).head(10))

pay_meth = df['payment_method'].value_counts()
print(pay_meth.head(1))

avg_cus = df.groupby('category')['customer_rating'].mean()
print(avg_cus)

avg_day = df.groupby('state')['delivery_days'].mean()
print(avg_day)

print(df['is_returned'].value_counts())

cat_ret = df.groupby('category')['is_returned'].mean() * 100.
print(cat_ret)
print(cat_ret.idxmax())

"""
Level 4 — Data Visualization
Use Matplotlib and Seaborn.
36. Create a bar chart for category-wise revenue.
37. Create a pie chart for payment method distribution.
38. Create a line chart for monthly revenue.
39. Create a horizontal bar chart for the top 10 products.
40. Create a histogram for customer ratings.
41. Create a heatmap showing correlations between numerical columns.
42. Create a bar chart comparing returned and non-returned orders. """

print('=============Level 4===================')

cat_rev = df.groupby('category')['revenue_inr'].sum()

plt.bar(cat_rev.index,cat_rev.values)
plt.xlabel('Category')
plt.ylabel('Revenue (₹)')
plt.title('Category Wise Revenue')
plt.tight_layout()
plt.savefig('visualizations/category_revenue.png',dpi=300)
plt.show()


pro_rev = df.groupby('product')['revenue_inr'].sum()
top = pro_rev.sort_values(ascending=False).head(5)
plt.figure(figsize=(12,8))
top.plot(kind = 'bar')
plt.title('Product Revenue')
plt.xlabel('Products')
plt.ylabel('Revenue (₹)')
plt.tight_layout()
plt.savefig('visualizations/product_revenue.png',dpi= 300)
plt.show() 

cat_pro = df.groupby('category')['profit_inr'].sum()
cat = cat_pro.sort_values(ascending=False)

cat.plot(kind='bar')
plt.title('Category Wise Profit')
plt.xlabel('Category')
plt.ylabel('Revenue (₹)')
plt.xticks(rotation = 45)
plt.tight_layout()
plt.savefig('visualizations/category_profit',dpi=300)
plt.show()

df['order_date'] = pd.to_datetime(df['order_date'])
df['month'] = df['order_date'].dt.month

monthly = df.groupby('month')['revenue_inr'].sum()

monthly.plot(kind = 'line',marker = 'o')
plt.xlabel('Month')
plt.ylabel("Revenue(₹)")
plt.title('Monthly Revenue')
plt.savefig('visualizations/monthly_revenue.png',dpi=300)
plt.show()  

monthly = df.groupby('month')['profit_inr'].sum()

monthly.plot(kind='line',marker = 'o')
plt.title('Monthly Profit')
plt.xlabel('Months')
plt.ylabel('Profits')
plt.savefig('visualizations/monthly_profit.png',dpi=300)
plt.show() 

sta_rev = df.groupby('state')['revenue_inr'].sum()
sta_rev = sta_rev.sort_values(ascending=False).head(5)

plt.figure(figsize=(10,8))
sta_rev.plot(kind='bar')

plt.title('State Wise Revenue')
plt.xlabel('Sates')
plt.ylabel('Revenue(₹)')
plt.xticks(rotation=45)
plt.savefig('visualizations/state_revenue.png',dpi=300)
plt.show() 

payment = df.groupby('payment_method')['revenue_inr'].sum()

payment.plot(kind='pie',autopct = '%1.1f%%')
plt.title('Payment Wise Reveune')
plt.savefig('visualizations/payment_revenue.png',dpi=300)
plt.show()


print('===============Level 5==================')

'''Q43 – Revenue and Profit Summary
1. Total revenue.
2. Total profit.
3. Overall profit margin percentage.
4. Average revenue per order.
5. Average customer rating.'''

print('==========Level 43=================')

total_rev = df['revenue_inr'].sum()
total_pro = df['profit_inr'].sum()

profit_margin = (total_pro / total_rev) * 100
avg_ord = total_rev / df['order_id'].nunique()
cus_rat = df['customer_rating'].mean()

print('Total Revenue:', total_rev)
print('Total Profit:', total_pro)
print('Profit Margin:', round(profit_margin, 2), '%')
print('Average Revenue per Order:', round(avg_ord, 2))
print('Average Customer Rating:', round(cus_rat, 2))

'''Q44 – Best and Worst Performing Categories
1. Category with the highest revenue.
2. Category with the lowest revenue.
3. Category with the highest profit.
4. Category with the lowest profit.'''

print('==============Level 44====================')

cat = df.groupby('category')['revenue_inr'].sum()
print(cat.idxmax())
print(cat.idxmin())

cat = df.groupby('category')['profit_inr'].sum()
print(cat.idxmax())
print(cat.idxmin())

'''Q45 – Top and Bottom Products
1. Top 5 products by total revenue.
2. Bottom 5 products by total revenue.
3. Top 5 products by total profit.
4. Bottom 5 products by total profit.'''

print('===========Level 45===============')

pro = df.groupby('product')['revenue_inr'].sum()

print(pro.sort_values(ascending=False).head(5))
print(pro.sort_values(ascending=False).tail(5))

pro = df.groupby('product')['profit_inr'].sum()

print(pro.sort_values(ascending=False).head(5))
print(pro.sort_values(ascending=False).tail(5))

'''Q46 – State-wise Return Rate
1. Return percentage for each state.
2. State with the highest return rate.
3. State with the lowest return rate.'''

print('========Level 46===============')
return_pre = df.groupby('state')['is_returned'].mean()*100
print(return_pre)
print(return_pre.sort_values(ascending=False).idxmax())
print(return_pre.sort_values(ascending=False).idxmin())

'''
Q47 – Delivery Time Analysis
1. Average delivery days for each state.
2. State with the fastest average delivery.
3. State with the slowest average delivery.
4. Display a bar chart of average delivery days by state.'''

print('=========Level 47===============')
del_days = df.groupby('state')['delivery_days'].mean()
print(del_days)
print(del_days.idxmax())
print(del_days.idxmin())

del_days.plot(kind='bar')
plt.title('Average Delivery Days')
plt.xlabel('States')
plt.ylabel('Delivery Days')
plt.xticks(rotation=45)
plt.savefig('visualizations/delivery_days.png',dpi=300)
plt.show()
'''
Q48 – Final Business Insights
1. Which state generates the highest total revenue?
2. Which product generates the highest total profit?
3. Which payment method generates the highest revenue?
4. Which category has the highest return rate?
5. Which state has the fastest average delivery? '''

print('==========Level 48============')

sta_rev = df.groupby('state')['revenue_inr'].sum()
print(sta_rev.idxmax())

pro_pro = df.groupby('product')['profit_inr'].sum()
print(pro_pro.idxmax())

pay_rev = df.groupby('payment_method')['revenue_inr'].sum()
print(pay_rev.idxmax())

cat_retu = df.groupby('category')['is_returned'].mean()*100
print(cat_retu.idxmax())

sta_del = df.groupby('state')['delivery_days'].mean()
print(sta_del.idxmin())
