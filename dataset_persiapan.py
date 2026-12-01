import os
import glob
import shutil
import random
import yaml

# 1. Aturan pemetaan kelas lama (16 kelas) -> kelas baru (5 kelas)
# Indeks lama: Indeks baru (0: Person, 1: Helmet, 2: No_Helmet, 3: Safety_Vest, 4: No_Vest)
CLASS_MAP = {
    2: 0,   # Human -> Person
    1: 1,   # Helmet -> Helmet
    8: 1,   # hat -> Helmet
    9: 1,   # helmet -> Helmet
    13: 2,  # no hat -> No_Helmet
    4: 3,   # Safety Vest -> Safety_Vest
    15: 3,  # vest -> Safety_Vest
    14: 4   # no vest -> No_Vest
}

SOURCE_DIR = "."
OUTPUT_DIR = os.path.abspath("./dataset_apd_bersih")

# 2. Kumpulkan semua gambar dari folder train, valid, dan test bawaan
semua_gambar = []
for folder in ["train", "valid", "test"]:
    semua_gambar.extend(glob.glob(os.path.join(SOURCE_DIR, folder, "images", "*.*")))

print(f"Total gambar ditemukan: {len(semua_gambar)}")

# Pasangkan setiap gambar dengan file label (.txt) dan bersihkan isi labelnya
data_valid = []
for img_path in semua_gambar:
    lbl_path = img_path.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
    lbl_path = os.path.splitext(lbl_path)[0] + ".txt"
    
    baris_baru = []
    if os.path.exists(lbl_path):
        with open(lbl_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                old_id = int(parts[0])
                if old_id in CLASS_MAP:
                    new_id = CLASS_MAP[old_id]
                    baris_baru.append(f"{new_id} " + " ".join(parts[1:]))
    
    if baris_baru:
        data_valid.append((img_path, baris_baru))

print(f"Total gambar bersih yang memiliki label APD/Orang: {len(data_valid)}")

# 3. Acak data dan bagi 70% Train, 15% Valid, 15% Test
random.seed(42)
random.shuffle(data_valid)

total = len(data_valid)
batas_train = int(0.70 * total)
batas_valid = int(0.85 * total)

pembagian = {
    "train": data_valid[:batas_train],
    "valid": data_valid[batas_train:batas_valid],
    "test":  data_valid[batas_valid:]
}

# 4. Salin gambar dengan nama file baru yang pendek & rapi (img_0001.jpg, dst.)
for split_name, items in pembagian.items():
    img_out = os.path.join(OUTPUT_DIR, split_name, "images")
    lbl_out = os.path.join(OUTPUT_DIR, split_name, "labels")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)
    
    for idx, (img_path, labels) in enumerate(items, start=1):
        ext = os.path.splitext(img_path)[1]
        nama_baru = f"{split_name}_{idx:05d}"  # Contoh: train_00001
        
        shutil.copy2(img_path, os.path.join(img_out, f"{nama_baru}{ext}"))
        with open(os.path.join(lbl_out, f"{nama_baru}.txt"), "w") as f:
            f.write("\n".join(labels))
            
    print(f"Folder {split_name.upper()}: {len(items)} gambar selesai diproses.")

# 5. Buat file data.yaml baru untuk 5 kelas bersih
yaml_baru = {
    "train": "../train/images",
    "val": "../valid/images",
    "test": "../test/images",
    "nc": 5,
    "names": ["Person", "Helmet", "No_Helmet", "Safety_Vest", "No_Vest"]
}

with open(os.path.join(OUTPUT_DIR, "data.yaml"), "w") as f:
    yaml.dump(yaml_baru, f, default_flow_style=False)

print("\nSelesai! Dataset bersih siap di folder:", OUTPUT_DIR)
