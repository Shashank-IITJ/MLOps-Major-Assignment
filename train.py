import joblib
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

print("Loading Olivetti Faces dataset...")
data = fetch_olivetti_faces()
X, y = data.data, data.target

# Split Data (70% Train, 30% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print("Training Decision Tree Classifier...")
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

print("Saving model to savedmodel.pth...")
joblib.dump(clf, 'savedmodel.pth')
print("Model saved successfully!")
