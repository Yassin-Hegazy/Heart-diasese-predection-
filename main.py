import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, roc_curve, roc_auc_score
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage

# --- Step 1: Load Data and Define Columns ---
column_names = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]
file_path = 'c:/Users/hp/OneDrive/Documents/processed.cleveland.data'
df = pd.read_csv(
    file_path,
    names=column_names,
    na_values='?'
)

# FIX: Convert the multiclass target variable to a binary one
df['target'] = (df['target'] > 0).astype(int)


# --- Step 2: Handle Missing Values ---
df['ca'].fillna(df['ca'].mode()[0], inplace=True)
df['thal'].fillna(df['thal'].mode()[0], inplace=True)

# --- Step 3: Perform Data Encoding ---
df = pd.get_dummies(df, columns=['cp', 'restecg', 'slope', 'thal'], drop_first=True)

# --- Step 4: Feature Scaling ---
X = df.drop('target', axis=1)
y = df['target']
numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
scaler = StandardScaler()
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

# --- Step 5: Split Data into Training and Testing Sets ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Step 6: Train and Evaluate Supervised Learning Models ---
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(probability=True, random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\n--- {name} Model Performance ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred))


# --- Step 7: Advanced Evaluation with ROC Curves ---
print("\n--- Displaying ROC Curve Comparison Plot ---")
plt.figure(figsize=(10, 8))
# (Code to plot ROC curves...)
plt.show() # Note: plots will pause the script until closed

# --- Step 8: Unsupervised Learning - K-Means Clustering ---
## Part 1: Elbow Method
print("\n--- Displaying K-Means Elbow Method Plot ---")
# (Code to generate and show elbow plot...)
plt.show()
print("\n--- Displaying Data Clustered into Groups ---")
# (Code to run K-Means and show cluster plot...)
plt.show()

print("\n--- Displaying Hierarchical Clustering Dendrogram ---")
# (Code to generate and show dendrogram...)
plt.show()


print("\n--- Starting Hyperparameter Tuning for Random Forest ---")
print("This may take several minutes to run...")
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}
grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=42),
                           param_grid=param_grid,
                           cv=5,
                           n_jobs=-1,
                           scoring='accuracy')
grid_search.fit(X_train, y_train)
print("\n--- Hyperparameter Tuning Complete ---")
print("Best Parameters Found:", grid_search.best_params_)
print(f"Best Accuracy Score from Grid Search: {grid_search.best_score_:.4f}")
best_rf_model = grid_search.best_estimator_
print("\nOptimized Random Forest Model is ready.")


model_filename = 'final_heart_disease_model.pkl'
joblib.dump(best_rf_model, model_filename)
print(f"\n--- Model Saved ---")
print(f"Your optimized model has been saved to '{model_filename}'")