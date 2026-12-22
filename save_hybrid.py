import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest

print("1. Dataset load aur train ho raha hai...")
data_path = 'dataset/dataset.csv'
df = pd.read_csv(data_path, header=None)

columns = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 
           'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in', 
           'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations', 
           'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login', 
           'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 
           'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate', 
           'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count', 
           'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate', 
           'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate', 
           'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'attack_type', 'level']
df.columns = columns

dos_attacks = ['neptune', 'smurf', 'back', 'teardrop', 'pod', 'land']
probe_attacks = ['satan', 'ipsweep', 'nmap', 'portsweep']

def assign_category(x):
    if x == 'normal':
        return 'Normal'
    elif x in dos_attacks:
        return 'DoS'
    elif x in probe_attacks:
        return 'Probe'
    else:
        return 'Other'

df['category'] = df['attack_type'].apply(assign_category)

text_cols = ['protocol_type', 'service', 'flag']
for col in text_cols:
    df[col] = LabelEncoder().fit_transform(df[col])

features = df.drop(['attack_type', 'level', 'category'], axis=1)
labels = df['category']

# Training on Normal + DoS
train_mask = (labels == 'Normal') | (labels == 'DoS')
X_train = features[train_mask]
y_train = (labels[train_mask] == 'DoS').astype(int)

# Scaler fit karna
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Random Forest train karna
print("2. Random Forest train ho raha hai...")
rf = RandomForestClassifier(n_estimators=50, random_state=42)
rf.fit(X_train_scaled, y_train)

# Isolation Forest train karna
print("3. Isolation Forest train ho raha hai...")
iso = IsolationForest(contamination=0.05, random_state=42)
iso.fit(X_train_scaled[y_train == 0])

# Models ko save karna (.pkl files)
print("4. Models save ho rahe hain...")
joblib.dump(rf, 'hybrid_rf.pkl')
joblib.dump(iso, 'hybrid_iso.pkl')
joblib.dump(scaler, 'hybrid_scaler.pkl')

print("✅ MashaAllah! Naye Hybrid models successfully save ho gaye hain!")