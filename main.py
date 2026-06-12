import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================
# 1. Load Dataset
# ==========================
df = pd.read_csv("housing.csv")

print("=" * 50)
print("DATASET SHAPE")
print("=" * 50)
print(df.shape)

print("\n" + "=" * 50)
print("FIRST 5 ROWS")
print("=" * 50)
print(df.head())

print("\n" + "=" * 50)
print("DATASET INFO")
print("=" * 50)
print(df.info())

print("\n" + "=" * 50)
print("MISSING VALUES")
print("=" * 50)
print(df.isnull().sum())

# ==========================
# 2. EDA
# ==========================

print("\n" + "=" * 50)
print("STATISTICAL SUMMARY")
print("=" * 50)
print(df.describe())

# Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ==========================
# 3. Feature Selection
# ==========================

X = df[['RM', 'LSTAT', 'PTRATIO']]
y = df['MEDV']

# ==========================
# 4. Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# 5. Linear Regression
# ==========================

model = LinearRegression()
model.fit(X_train, y_train)

# ==========================
# 6. Prediction
# ==========================

y_pred = model.predict(X_test)

# ==========================
# 7. Evaluation
# ==========================

mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")

# ==========================
# 8. Feature Importance
# ==========================

importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

print("\n")
print(importance)

plt.figure(figsize=(6, 4))
sns.barplot(
    x='Coefficient',
    y='Feature',
    data=importance
)

plt.title("Feature Importance")
plt.show()

# ==========================
# 9. Sample Prediction
# ==========================

sample_house = [[6.5, 5.0, 15.0]]

prediction = model.predict(sample_house)

print("\n" + "=" * 50)
print("SAMPLE HOUSE PRICE PREDICTION")
print("=" * 50)
print("Predicted Price:", prediction[0])