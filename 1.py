import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error


np.random.seed(42)

data = pd.read_csv("energy_usage_plus.csv")

print(data.head()) 


data['season'] = np.random.choice(['winter', 'summer'], size=len(data))
data['district_type'] = np.random.choice(['industrial', 'residential'], size=len(data))


data = pd.get_dummies(data, columns=['season', 'district_type'])


X = data.drop('consumption', axis=1)
y = data['consumption']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


mape = mean_absolute_percentage_error(y_test, y_pred) * 100
print(f"Середня похибка (MAPE): {mape:.2f}%")


plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Справжні значення")
plt.ylabel("Прогноз")
plt.title("Справжня vs Прогнозована")
plt.show()