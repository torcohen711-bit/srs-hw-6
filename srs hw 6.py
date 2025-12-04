import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import accuracy_score
from sklearn.linear_model import Ridge, RidgeCV, Lasso
from sklearn.linear_model import ElasticNet

df = pd.read_csv("/Users/torcohen/Downloads/diamonds.csv")
x = df[['carat', 'y', 'x', 'z']]
y = df['price']

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size = 0.2, random_state=42)

model = LinearRegression()

model.fit(x_train, y_train)
print("Linear Regression:")
print(model.intercept_)
print(model.coef_)

y_pred = model.predict(x_test)

predictions = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print(predictions.head())

ridgeReg = Ridge(alpha=10)
ridgeReg.fit(x_train,y_train)
train_score_ridge = ridgeReg.score(x_train,y_train)
test_score_ridge = ridgeReg.score(x_test,y_test)


print("The train score for ridge model is {}".format(train_score_ridge))
print("The test score for ridge model is {}".format(test_score_ridge))

Lasso = Lasso(alpha=10)
Lasso.fit(x_train,y_train)
train_score_Lasso = Lasso.score(x_train,y_train)
test_score_Lasso = Lasso.score(x_test,y_test)

print("The train score for Lasso is {}".format(train_score_Lasso))
print("The test score for Lasso is {}".format(test_score_Lasso))


elasticNet = ElasticNet(alpha = 10, l1_ratio=0.5)
elasticNet.fit(x_train,y_train)
train_score_ElasticNet = elasticNet.score(x_train,y_train)
test_score_ElasticNet = elasticNet.score(x_test,y_test)

print("The train score for ElasticNet is {}".format(train_score_ElasticNet))
print("The test score for ElasticNet is {}".format(test_score_ElasticNet))