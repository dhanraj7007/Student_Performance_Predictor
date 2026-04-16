import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
data = pd.read_csv("student_data.csv")

# Features & target
X = data[['Hours_Studied', 'Sleep_Hours', 'Attendance']]
y = data['Marks']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model properly
joblib.dump(model, "model.pkl")

print("Model successfully trained & saved ✅")