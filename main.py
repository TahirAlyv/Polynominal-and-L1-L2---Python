import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error


df = pd.read_excel("income_predictor.xlsx")


X = df[["Age","EducationLevel","Experience_years","WeeklyHours","CityCostIndex"]].fillna(df.mean(numeric_only=True))
df = df[["Income_AZN"]].fillna(df.median(numeric_only=True))
y = df["Income_AZN"]


model = LinearRegression()


scores = cross_val_score(model, X, y, cv=5, scoring="r2")
print("Her fold uzre score : ", scores)
print("Orta R2", np.mean(scores))


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)
print("Train score : ", model.score(X_train, y_train))
print("Test score : ", model.score(X_test, y_test))


X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)
print("Poly Train score : ", model.score(X_train, y_train))
print("Poly Test score : ", model.score(X_test, y_test))


scores = cross_val_score(model, X_poly, y, cv=5, scoring="r2")
print("Her fold uzre score : ", scores)
print("Orta R2", np.mean(scores))


ridge = Ridge(alpha=10)
lasso = Lasso(alpha=1000)
ridge.fit(X_train, y_train)
lasso.fit(X_train, y_train)
print("Ridge score : ", ridge.score(X_test, y_test))
print("Lasso score : ", lasso.score(X_test, y_test))
