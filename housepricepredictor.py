#house price prediction based on area and many more factors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import seaborn as sns

# Load dataset
df = pd.read_csv("C:\\Users\\devmi\\Downloads\\house_prices.csv")
print("First 5 rows before dropping:")
print(df.head())

# Drop unwanted columns
df = df.drop(columns=['State', 'City'], errors='ignore')
print("First 5 rows after dropping:")
print(df.head())

# Check missing values
print("Missing values per column:")
print(df.isnull().sum())

# Visualize missing values (optional)
sns.heatmap(df.isnull(), cmap="YlGnBu", cbar=False)
plt.show()

#split the data

x=df.drop("Price", axis=1)
y=df["Price"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

#traning and predicting

model = LinearRegression()
model.fit(x_train, y_train)
print(model.score(x_test, y_test))

predictions = model.predict(x_test)
print(predictions)

#evaluate

error=np.sqrt(metrics.mean_squared_error(y_test, predictions))
print(error)
