# Employ Promotion Prediction 
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

data = {
    'training_hours': [2, 3, 5, 6, 8, 1, 7, 4, 9, 2, 6, 3],
    'attendance': [50, 60, 75, 80, 90, 40, 85, 65, 95, 45, 78, 55],
    'performance_score': [35, 40, 55, 65, 80, 25, 75, 45, 90, 30, 70, 42],
    'promotion': [0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0]
}
df = pd.DataFrame(data)
print(df)


X = df[['training_hours', 'attendance', 'performance_score']]
y = df['promotion']
print(X)
print(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, random_state = 42)
print(X_train.shape)
print(X_test.shape)

scaler = StandardScaler()
X_train= scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print(X_train)

Knn = KNeighborsClassifier(n_neighbors= 3)
Knn.fit(X_train, y_train)

y_pred = Knn.predict(X_test)
print(y_pred)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy score: ", accuracy)

cm = confusion_matrix(y_test, y_pred)
print(cm)

new_employee = pd.DataFrame({
    'training_hours': [5],
    'attendance': [75],
    'performance_score': [60]
})
new_employee_scaled = scaler.transform(new_employee)

prediction = Knn.predict(new_employee_scaled)
print("Predicted result: ", prediction)
