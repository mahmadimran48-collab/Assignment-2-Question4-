import pandas as pd
#Machine learning Library
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

#Demo data
data = {
    'Temperature': [32, 30, 34, 28, 27, 25, 24, 26, 22, 23,
                    20, 18, 19, 16, 21, 33, 29, 25, 17, 24],

    'Humidity': [35, 40, 30, 45, 50, 60, 65, 55, 70, 68,
                 85, 90, 88, 95, 82, 38, 42, 72, 93, 62],

    'WindSpeed': [8, 10, 6, 12, 14, 12, 15, 10, 18, 16,
                  20, 22, 25, 28, 24, 9, 11, 17, 26, 13],

    'Pressure': [1018, 1015, 1020, 1013, 1012, 1008, 1007,
                 1010, 1005, 1006, 1002, 999, 1000, 996,
                 1003, 1017, 1014, 1004, 997, 1009],

    'Weather': ['Sunny', 'Sunny', 'Sunny', 'Sunny', 'Sunny',
                'Cloudy', 'Cloudy', 'Cloudy', 'Cloudy', 'Cloudy',
                'Rainy', 'Rainy', 'Rainy', 'Rainy', 'Rainy',
                'Sunny', 'Sunny', 'Cloudy', 'Rainy', 'Cloudy']
}

df = pd.DataFrame(data)

print(df)
#Divided the demo data into 2 columns
X = df[['Temperature', 'Humidity', 'WindSpeed', 'Pressure']]

y = df['Weather']
#Given data is classified for Machine
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(y_pred)

accuracy = model.score(X_test, y_test)

print("Accuracy:", accuracy)

new_weather = pd.DataFrame({
    'Temperature': [31],
    'Humidity': [40],
    'WindSpeed': [9],
    'Pressure': [1016]
})

prediction = model.predict(new_weather)

print("Predicted Weather:", prediction[0])





