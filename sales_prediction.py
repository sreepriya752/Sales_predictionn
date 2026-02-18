# =======================
# 1. Import Libraries
# =======================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# =======================
# 2. Load Dataset
# =======================
# Make sure Advertising.csv is in the same folder
df = pd.read_csv("Advertising.csv")
print(df.head())
print("\nDataset shape:", df.shape)

# =======================
# 3. Data Exploration
# =======================
sns.pairplot(df, x_vars=['TV', 'Radio', 'Newspaper'], y_vars='Sales', height=4, aspect=1, kind='scatter')
plt.show()

# Correlation heatmap
plt.figure(figsize=(6,4))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.show()

# =======================
# 4. Features & Target
# =======================
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

# =======================
# 5. Train-Test Split
# =======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =======================
# 6. Train Model
# =======================
model = LinearRegression()
model.fit(X_train, y_train)

print("\nIntercept:", model.intercept_)
print("Coefficients:", model.coef_)

# =======================
# 7. Predictions
# =======================
y_pred = model.predict(X_test)

# =======================
# 8. Evaluation
# =======================
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nMean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R² Score:", r2)

# =======================
# 9. Visualization
# =======================
plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red')
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()