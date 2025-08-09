# Cardiovascular Disease Prediction
# Save file as `cardio_prediction.ipynb` (Jupyter) or `cardio_prediction.py`
# Dataset expected as 'heart.csv' in same directory. Adjust path if needed.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# ---------- 1. Load dataset ----------
# Common columns for popular heart datasets (UCI, Cleveland, etc.) vary.
# This script assumes a binary target column named 'target' or 'HeartDisease' or 'hd'.
# If your docx's dataset has different column names, adjust accordingly.

df = pd.read_csv('heart.csv')  # change path if needed
print("Dataset shape:", df.shape)
print(df.head())

# ---------- 2. Quick info ----------
print("\nData info:")
print(df.info())
print("\nMissing values per column:")
print(df.isnull().sum())

# If there are missing values, show simple handling (drop or impute)
if df.isnull().sum().sum() > 0:
    print("\nFilling missing values with median for numeric columns...")
    num_cols = df.select_dtypes(include=np.number).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    print("Missing values after fill:", df.isnull().sum().sum())

# ---------- 3. Basic EDA ----------
# Basic statistics
print("\nDescriptive stats:")
print(df.describe())

# Histograms for each numeric feature
num_cols = df.select_dtypes(include=np.number).columns.tolist()
plt.figure(figsize=(14, 10))
df[num_cols].hist(bins=15, figsize=(14, 10))
plt.suptitle("Feature distributions")
plt.tight_layout()
plt.show()

# Countplot for target
target_col = None
for candidate in ['target', 'HeartDisease', 'hd', 'cardio', 'disease', 'output']:
    if candidate in df.columns:
        target_col = candidate
        break
if target_col is None:
    # If the dataset uses the last column as target, assume that
    target_col = df.columns[-1]
    print(f"No standard target column found. Using last column: '{target_col}' as target.")

print(f"\nUsing '{target_col}' as target column.")

sns.countplot(x=target_col, data=df)
plt.title('Target distribution')
plt.show()

# Boxplots to spot outliers for selected numeric features
plt.figure(figsize=(12, 6))
sns.boxplot(data=df[num_cols].iloc[:, :8])  # first 8 numeric features
plt.xticks(rotation=45)
plt.title("Boxplots (first 8 numeric features)")
plt.show()

# ---------- 4. Correlation matrix ----------
plt.figure(figsize=(14, 10))
corr = df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Correlation matrix")
plt.show()

# Show most correlated features with target
if target_col in corr.columns:
    corr_target = corr[target_col].drop(target_col).abs().sort_values(ascending=False)
    print("\nTop features most correlated with the target:")
    print(corr_target.head(10))

# ---------- 5. Preprocessing ----------
# Separate X and y
X = df.drop(columns=[target_col])
y = df[target_col]

# For categorical columns (if any), do one-hot encoding
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
if len(cat_cols) > 0:
    print("Categorical columns detected, performing one-hot encoding:", cat_cols)
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------- 6. Define models ----------
models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'SVM': SVC(probability=True, random_state=42),
    'KNN': KNeighborsClassifier(),
    'DecisionTree': DecisionTreeClassifier(random_state=42),
    'RandomForest': RandomForestClassifier(random_state=42)
}

# ---------- 7. Train & evaluate models ----------
results = []
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    try:
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        auc = roc_auc_score(y_test, y_proba)
    except Exception:
        auc = None
    print(f"{name} accuracy: {acc:.4f} | ROC AUC: {auc if auc is not None else 'NA'}")
    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=4))
    results.append({'model': name, 'accuracy': acc, 'roc_auc': auc})

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=np.unique(y))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.unique(y))
    disp.plot(cmap='Blues')
    plt.title(f"{name} - Confusion Matrix")
    plt.show()

# Summary table
results_df = pd.DataFrame(results).sort_values(by='accuracy', ascending=False).reset_index(drop=True)
print("\nModel comparison:")
print(results_df)

# ---------- 8. Plot ROC curves ----------
plt.figure(figsize=(8, 6))
for name, model in models.items():
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend()
plt.show()

# ---------- 9. Cross-validation on top models ----------
print("\nCross-validation (5-fold) on selected models:")
top_models = results_df['model'].tolist()[:3]  # top 3 by accuracy
for name in top_models:
    model = models[name]
    scores = cross_val_score(model, scaler.transform(X), y, cv=5, scoring='accuracy')
    print(f"{name}: CV mean accuracy = {scores.mean():.4f} (+/- {scores.std():.4f})")

# ---------- 10. Hyperparameter tuning (example for RandomForest and SVM) ----------
# Tuning RandomForest quickly
print("\nHyperparameter tuning for RandomForest (simple grid)...")
rf = RandomForestClassifier(random_state=42)
rf_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5]
}
rf_grid = GridSearchCV(rf, rf_params, cv=5, scoring='accuracy', n_jobs=-1)
rf_grid.fit(X_train_scaled, y_train)
print("Best RF params:", rf_grid.best_params_)
best_rf = rf_grid.best_estimator_

# Tuning SVM (linear vs rbf C values)
print("\nHyperparameter tuning for SVM (simple grid)...")
svm = SVC(probability=True, random_state=42)
svm_params = {'C': [0.1, 1, 10], 'kernel': ['rbf', 'linear']}
svm_grid = GridSearchCV(svm, svm_params, cv=5, scoring='accuracy', n_jobs=-1)
svm_grid.fit(X_train_scaled, y_train)
print("Best SVM params:", svm_grid.best_params_)
best_svm = svm_grid.best_estimator_

# ---------- 11. Re-evaluate tuned models ----------
tuned_models = {'RandomForest_tuned': best_rf, 'SVM_tuned': best_svm}
for name, model in tuned_models.items():
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print(f"{name} accuracy: {acc:.4f}, ROC AUC: {auc:.4f}")

# Compare final best model among all
all_candidates = {**models, **tuned_models}
best_name, best_score = None, -1
for name, model in all_candidates.items():
    # Ensure we have predict_proba or fallback to predict
    try:
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
    except Exception as e:
        print("Skipping", name, "due to prediction error:", e)
        continue
    print(f"{name} -> accuracy: {acc:.4f}")
    if acc > best_score:
        best_score = acc
        best_name = name

print(f"\nSelected best model: {best_name} with accuracy {best_score:.4f}")
best_model = all_candidates[best_name]

# ---------- 12. Save the best model and scaler ----------
joblib.dump(best_model, 'best_heart_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Saved best model to 'best_heart_model.pkl' and scaler to 'scaler.pkl'.")

# ---------- 13. Example: Load & predict on a sample ----------
# Example: take first row of test set and predict
sample = X_test.iloc[0:1, :]
sample_scaled = scaler.transform(sample)
pred = best_model.predict(sample_scaled)
prob = best_model.predict_proba(sample_scaled)[:, 1] if hasattr(best_model, "predict_proba") else None
print("\nExample prediction for one sample:")
print("Predicted label:", pred[0])
if prob is not None:
    print("Predicted probability of positive class:", prob[0])

# ---------- 14. Save a short report CSV summarizing model performance ----------
results_df.to_csv('model_comparison.csv', index=False)
print("Saved model comparison to 'model_comparison.csv'.")
