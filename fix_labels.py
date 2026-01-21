import os

LABEL_DIR = "dataset/labels/train"

# OLD_ID : NEW_ID
id_map = {
    "1": "0",    # person
    "15": "1",   # helmet
    "16": "2"    # jacket
}

for file in os.listdir(LABEL_DIR):
    if not file.endswith(".txt"):
        continue

    file_path = os.path.join(LABEL_DIR, file)
    new_lines = []

    with open(file_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if parts and parts[0] in id_map:
                parts[0] = id_map[parts[0]]
                new_lines.append(" ".join(parts))

    with open(file_path, "w") as f:
        f.write("\n".join(new_lines))

print("✅ Label IDs fixed successfully")
