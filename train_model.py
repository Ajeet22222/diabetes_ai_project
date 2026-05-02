import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATASET ──────────────────────────────────────────
print("📂 Loading dataset...")
df = pd.read_csv('diabetes.csv')
print(f"✅ Dataset loaded! Shape: {df.shape}")
print(f"📊 Columns: {list(df.columns)}")

# ── 2. CLEAN DATA (replace 0s with average) ──────────────────
print("\n🧹 Cleaning data...")
cols_to_fix = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols_to_fix:
    df[col] = df[col].replace(0, df[col].mean())
print("✅ Data cleaned!")

# ── 3. SPLIT INTO INPUT & OUTPUT ─────────────────────────────
X = df.drop('Outcome', axis=1)   # Input features (patient data)
y = df['Outcome']                  # Output (0 = No Diabetes, 1 = Diabetes)

# ── 4. SPLIT INTO TRAINING & TESTING ─────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n📚 Training samples: {len(X_train)}")
print(f"🧪 Testing samples:  {len(X_test)}")

# ── 5. SCALE THE DATA ─────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 6. TRAIN 3 MODELS & PICK THE BEST ────────────────────────
print("\n🤖 Training AI models...")

models = {
    "Random Forest":     RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(random_state=42),
    "SVM":               SVC(probability=True, random_state=42)
}

best_model = None
best_accuracy = 0
best_name = ""
results = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    results[name] = acc
    print(f"   {name}: {acc*100:.2f}% accuracy")
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_name = name

print(f"\n🏆 Best Model: {best_name} with {best_accuracy*100:.2f}% accuracy!")

# ── 7. SAVE THE MODEL & SCALER ────────────────────────────────
print("\n💾 Saving model...")
with open('model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('model_results.pkl', 'wb') as f:
    pickle.dump({
        'results': results,
        'best_name': best_name,
        'best_accuracy': best_accuracy,
        'X_test': X_test_scaled,
        'y_test': y_test,
        'feature_names': list(X.columns),
        'df': df
    }, f)

print("✅ Model saved successfully!")
print("\n🎉 AI Brain is ready! Now run the web app.")