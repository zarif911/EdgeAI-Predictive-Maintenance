import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from micromlgen import port

# 1. Load Datasets
normal = pd.read_csv('normal_data.csv')
unbalanced = pd.read_csv('unbalanced_data.csv')
stalled = pd.read_csv('stalled_data.csv')

# 2. Add Class IDs
normal['label'] = 0
unbalanced['label'] = 1
stalled['label'] = 2

# 3. Merge Datasets
df = pd.concat([normal, unbalanced, stalled], ignore_index=True)
X = df[['ax', 'ay', 'az', 'audio_rms']].values # 4 Features
y = df['label'].values

# 4. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train SVM with RBF Kernel
svm = SVC(kernel='rbf', gamma='scale', C=1.0)
svm.fit(X_train, y_train)

# Output evaluation
y_pred = svm.predict(X_test)
print("=== 4-Feature Multimodal SVM Report ===")
print(classification_report(y_test, y_pred, target_names=['NORMAL', 'UNBALANCED', 'STALLED']))

# 6. Export to C++ Header File
cpp_code = port(svm, class_map={0: 'NORMAL', 1: 'UNBALANCED', 2: 'STALLED'})
with open('model.h', 'w') as f:
    f.write(cpp_code)

print("\n[+] Success: C++ model 'model.h' updated with audio support!")