import os
import gzip
import shutil
import pandas as pd

def import_nsl_kdd():
    print("[Import] Processing NSL-KDD dataset...")
    src_file = "/Users/Siddhesh/My-Files/MANET/NSL-KDD/KDDTrain+.txt"
    dest_dir = "/Users/Siddhesh/My-Files/MANET/manet_secure_routing/datasets/raw/nsl_kdd"
    dest_file = os.path.join(dest_dir, "nsl_kdd_train.csv")
    
    if not os.path.exists(src_file):
        print(f"[Import] Warning: NSL-KDD source file not found at {src_file}")
        return False
        
    os.makedirs(dest_dir, exist_ok=True)
    
    # NSL-KDD column names (41 features + label + difficulty_score)
    cols = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
        'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
        'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
        'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
        'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
        'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
        'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
        'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
        'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty_score'
    ]
    
    # Read the text file (comma separated, no header)
    df = pd.read_csv(src_file, header=None, names=cols)
    # We drop the difficulty_score as it is not part of the standard KDD features
    df = df.drop(columns=['difficulty_score'])
    
    # Save as CSV
    df.to_csv(dest_file, index=False)
    print(f"[Import] Successfully imported NSL-KDD to {dest_file} ({len(df)} rows)")
    return True

def import_kdd_cup():
    print("[Import] Processing KDD Cup 1999 dataset...")
    src_zip = "/Users/Siddhesh/My-Files/MANET/KDD CUP/kddcup.data_10_percent.gz"
    dest_dir = "/Users/Siddhesh/My-Files/MANET/manet_secure_routing/datasets/raw/kdd99"
    dest_file = os.path.join(dest_dir, "kdd99.csv")
    
    if not os.path.exists(src_zip):
        print(f"[Import] Warning: KDD Cup source zip not found at {src_zip}")
        return False
        
    os.makedirs(dest_dir, exist_ok=True)
    
    # Unzip if not already unzipped
    temp_txt = os.path.join(dest_dir, "kddcup.data_10_percent")
    with gzip.open(src_zip, 'rb') as f_in:
        with open(temp_txt, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
            
    # KDD Cup 99 column names (41 features + label)
    cols = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
        'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
        'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
        'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
        'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
        'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
        'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
        'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
        'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label'
    ]
    
    df = pd.read_csv(temp_txt, header=None, names=cols)
    # Strip any trailing periods from the labels (common in KDD99)
    df['label'] = df['label'].astype(str).str.rstrip('.')
    
    df.to_csv(dest_file, index=False)
    
    # Clean up temp file
    if os.path.exists(temp_txt):
        os.remove(temp_txt)
        
    print(f"[Import] Successfully imported KDD Cup 99 to {dest_file} ({len(df)} rows)")
    return True

def import_cicids2017():
    print("[Import] Processing CICIDS2017 dataset...")
    src_dir = "/Users/Siddhesh/My-Files/MANET/CICIDS2017"
    dest_dir = "/Users/Siddhesh/My-Files/MANET/manet_secure_routing/datasets/raw/cicids2017"
    dest_file = os.path.join(dest_dir, "cicids2017.csv")
    
    if not os.path.exists(src_dir):
        print(f"[Import] Warning: CICIDS2017 source directory not found at {src_dir}")
        return False
        
    os.makedirs(dest_dir, exist_ok=True)
    
    # To prevent out-of-memory errors and long CPU training times during validation,
    # we load a representative balanced subset of the raw day files (focusing on Friday DDoS & Wednesday DoS).
    target_files = [
        "Wednesday-workingHours.pcap_ISCX.csv",  # Contains DoS attacks
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",  # Contains DDoS attacks
        "Monday-WorkingHours.pcap_ISCX.csv"  # Contains Benign normal traffic
    ]
    
    combined_dfs = []
    
    for filename in target_files:
        filepath = os.path.join(src_dir, filename)
        if os.path.exists(filepath):
            print(f"[Import] Reading {filename}...")
            # Load a subset of each file to keep total size reasonable (~50,000 samples per file)
            df = pd.read_csv(filepath)
            
            # Simple downsampling to prevent extremely slow CPU training
            # We sample up to 50k rows from each daily file
            if len(df) > 50000:
                df = df.sample(n=50000, random_state=42)
            combined_dfs.append(df)
        else:
            print(f"[Import] Warning: Daily file {filename} not found in {src_dir}")
            
    if not combined_dfs:
        print("[Import] Error: No daily files could be read.")
        return False
        
    combined_df = pd.concat(combined_dfs, ignore_index=True)
    
    # Strip leading/trailing whitespaces from column names (common in CICIDS2017)
    combined_df.columns = combined_df.columns.str.strip()
    
    combined_df.to_csv(dest_file, index=False)
    print(f"[Import] Successfully imported CICIDS2017 to {dest_file} ({len(combined_df)} rows)")
    return True

def main():
    print("--- Starting Import of Real Datasets ---")
    nsl_ok = import_nsl_kdd()
    kdd_ok = import_kdd_cup()
    cic_ok = import_cicids2017()
    print("--- Import Completed ---")

if __name__ == "__main__":
    main()
