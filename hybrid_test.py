import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest

print("1. Dataset load ho raha hai... (Please wait)")
# NSL-KDD Dataset load karna
data_path = 'dataset/dataset.csv'
df = pd.read_csv(data_path, header=None)

# Columns ke naam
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

# Attack categories define kar rahe hain
dos_attacks = ['neptune', 'smurf', 'back', 'teardrop', 'pod', 'land']
probe_attacks = ['satan', 'ipsweep', 'nmap', 'portsweep'] # Yeh hamara CHUPA HUA (Unseen) attack hoga!

# Labels assign karna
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

# Text columns ko numbers mein convert karna
text_cols = ['protocol_type', 'service', 'flag']
for col in text_cols:
    df[col] = LabelEncoder().fit_transform(df[col])

# Non-numeric columns drop karna
features = df.drop(['attack_type', 'level', 'category'], axis=1)
labels = df['category']

# --- ZERO-DAY SPLIT: Probe attack ko training se 100% NIKAAL DENA ---
print("2. Training aur Testing sets tayaar ho rahe hain...")

# Training Data: Sirf Normal aur DoS (Probe bilkul nahi hoga!)
train_mask = (labels == 'Normal') | (labels == 'DoS')
X_train = features[train_mask]
y_train = (labels[train_mask] == 'DoS').astype(int) # Normal=0, DoS=1

# Testing Data: Normal, DoS aur Chupa hua Probe attack
test_normal = features[labels == 'Normal'].sample(n=5000, random_state=42)
test_known = features[labels == 'DoS'].sample(n=5000, random_state=42)
test_unseen = features[labels == 'Probe'].sample(n=5000, random_state=42)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
test_normal_scaled = scaler.transform(test_normal)
test_known_scaled = scaler.transform(test_known)
test_unseen_scaled = scaler.transform(test_unseen)

# --- MODEL 1: Random Forest Train Karna ---
print("3. Random Forest (Supervised Model) train ho raha hai...")
rf = RandomForestClassifier(n_estimators=50, random_state=42)
rf.fit(X_train_scaled, y_train)

# --- MODEL 2: Isolation Forest Train Karna ---
print("4. Isolation Forest (Anomaly Detector) train ho raha hai...")
iso = IsolationForest(contamination=0.05, random_state=42)
iso.fit(X_train_scaled[y_train == 0])

# --- EVALUATION FUNCTION (Formula Test Karna) ---
def evaluate(X_data):
    p_attack_rf = rf.predict_proba(X_data)[:, 1]
    
    raw_iso_scores = -iso.score_samples(X_data)
    iso_norm = (raw_iso_scores - raw_iso_scores.min()) / (raw_iso_scores.max() - raw_iso_scores.min() + 1e-8)
    
    # AAPKA FORMULA: Weighted Additive Risk Fusion
    threat_score = 0.5 * p_attack_rf + 0.5 * iso_norm
    
    pred_rf = p_attack_rf >= 0.5
    pred_hybrid = threat_score >= 0.35 # Decision Threshold
    
    return pred_rf, pred_hybrid

# Results calculate karna
rf_norm, hyb_norm = evaluate(test_normal_scaled)
rf_known, hyb_known = evaluate(test_known_scaled)
rf_unseen, hyb_unseen = evaluate(test_unseen_scaled)

print("\n" + "="*60)
print("             ASLI EXPERIMENT RESULTS (SUMMARY)             ")
print("="*60)
print(f"{'Metric / Attack Type':<30} | {'Random Forest':<15} | {'Proposed Hybrid':<15}")
print("-"*60)
print(f"{'Known Attack Detection (DoS)':<30} | {rf_known.mean()*100:.2f}%{'':<9} | {hyb_known.mean()*100:.2f}%")
print(f"{'Unseen Zero-Day (Probe)':<30} | {rf_unseen.mean()*100:.2f}%{'':<9} | {hyb_unseen.mean()*100:.2f}%")
print(f"{'False Alarm Rate (Normal)':<30} | {rf_norm.mean()*100:.2f}%{'':<9} | {hyb_norm.mean()*100:.2f}%")
print("="*60)