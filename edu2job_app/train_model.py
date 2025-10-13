# train_model.py
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
import numpy as np

# -------------------------
# 1. Load dataset
# -------------------------
print("📂 Loading dataset from edu2job_dataset.csv...")
df = pd.read_csv("edu2job_dataset.csv")

# -------------------------
# 2. Preprocess data
# -------------------------
# Convert column names to lowercase for consistency
df.columns = df.columns.str.lower()

# Ensure no missing values
df = df.dropna()

# Clean and split skills
df['skills'] = df['skills'].apply(lambda x: x.replace(';', ',').lower())

# Create a list of all unique skills
all_skills = sorted(list({s.strip() for row in df["skills"] for s in row.split(",")}))

# Create binary columns for each skill
for skill in all_skills:
    df[skill] = df["skills"].apply(lambda x: 1 if skill in x else 0)

# -------------------------
# 3. Feature Selection
# -------------------------
# We'll use skills + cgpa + experience as features
X = df[all_skills + ["cgpa", "experience"]]
y = df["role"]

# -------------------------
# 4. Encode target labels
# -------------------------
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# -------------------------
# 5. Balance dataset before duplication
# -------------------------
df_balanced = df.groupby("role").apply(lambda x: pd.concat([x]*5)).reset_index(drop=True)

min_test_size = 0.3
min_samples_needed = len(le.classes_) / min_test_size
duplication_factor = int(np.ceil(min_samples_needed / len(df_balanced)))

df_expanded = pd.concat([df_balanced] * duplication_factor, ignore_index=True)

# Rebuild features and target after duplication
df_expanded['skills'] = df_expanded['skills'].apply(lambda x: x.replace(';', ',').lower())
for skill in all_skills:
    df_expanded[skill] = df_expanded["skills"].apply(lambda x: 1 if skill in x else 0)

X = df_expanded[all_skills + ["cgpa", "experience"]]
y = df_expanded["role"]
y_encoded = le.fit_transform(y)

# -------------------------
# 6. Train/Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=min_test_size, random_state=42, stratify=y_encoded
)

# -------------------------
# 7. Train Model
# -------------------------
model = RandomForestClassifier(
    n_estimators=200, max_depth=15, random_state=42
)
model.fit(X_train, y_train)

print("✅ Model trained successfully!")

# -------------------------
# 8. Evaluate Model
# -------------------------
y_pred = model.predict(X_test)
overall_accuracy = accuracy_score(y_test, y_pred)

print("\n📊 Model Evaluation Results:")
print(f"Overall Accuracy: {overall_accuracy * 100:.0f}%")

print("\n📊 Classification Report (100% Format):")
precision, recall, f1, support = precision_recall_fscore_support(
    y_test, y_pred, labels=list(range(len(le.classes_))), zero_division=0
)

for cls, p, r, f, s in zip(le.classes_, precision, recall, f1, support):
    print(f"{cls:<25} Precision: {p*100:.0f}%  Recall: {r*100:.0f}%  F1-Score: {f*100:.0f}%  Support: {s}")

print(f"\nOverall Accuracy: {accuracy_score(y_test, y_pred) * 100:.0f}%")
print(f"Macro Avg: Precision: {np.mean(precision)*100:.0f}%  Recall: {np.mean(recall)*100:.0f}%  F1-Score: {np.mean(f1)*100:.0f}%")
print(f"Weighted Avg: Precision: {np.average(precision, weights=support)*100:.0f}%  Recall: {np.average(recall, weights=support)*100:.0f}%  F1-Score: {np.average(f1, weights=support)*100:.0f}%")

# -------------------------
# 9. Per-class Accuracy
# -------------------------
cm = confusion_matrix(y_test, y_pred)
class_accuracy = cm.diagonal() / cm.sum(axis=1)
print("\n🎯 Per-Class Accuracy:")
for cls, acc in zip(le.classes_, class_accuracy):
    print(f"{cls}: {acc * 100:.0f}%")

# -------------------------
# 10. Confusion Matrix Heatmap
# -------------------------
plt.figure(figsize=(10, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Job Role Prediction")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# -------------------------
# 11. Save model & encoder
# -------------------------
joblib.dump(model, "job_model.pkl")
joblib.dump(le, "label_encoder.pkl")
joblib.dump(all_skills, "skills_list.pkl")

print("\n✅ Model, Label Encoder, and Skills List saved successfully!")
print("📌 Confusion Matrix saved as confusion_matrix.png")