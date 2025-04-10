from sklearn.datasets import load_diabetes
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# ✅ Load the dataset
data = load_diabetes(as_frame=True)
df = data.frame

# ✅ Prepare the data
X = df.drop("target", axis=1)
y = df["target"]

# ✅ Split into train & test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ✅ Train model_dec
model_dec = DecisionTreeRegressor()
model_dec.fit(X_train, y_train)

model_lin=LinearRegression()
model_lin.fit(X_train,y_train)

# ✅ Predict
predictions_dec = model_dec.predict(X_test)
predictions_lin = model_lin.predict(X_test)

# ✅ Evaluate
mse_reg = mean_squared_error(y_test, predictions_dec)
mse_lin = mean_squared_error(y_test, predictions_lin)
print("Mean Squared Error from  decision tree:", mse_reg)
print("Mean Squared Error from linear:", mse_lin)


# ✅ Plot
plt.scatter(y_test, predictions_dec, alpha=0.5)
plt.scatter(y_test, predictions_lin, alpha=0.5)

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted Diabetes Progression")
plt.show()
