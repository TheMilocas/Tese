import json
import csv
import os
import random
import pandas as pd

# Paths (adjust these)
config_path = "datasets/celebahq/annotation/celebahq_id2file.json"
input_csv = "datasets/celebahq/test/embeddings.csv"
output_csv = "output_pairs.csv"

with open(config_path, "r") as f:
    id2file = json.load(f)

image_to_person = {}
for person_id, images in id2file.items():
    for img_num in images:
        image_to_person[str(img_num)] = person_id

# Read CSV
df = pd.read_csv(input_csv, header=None, names=["path"])

pairs = []
for path in df["path"]:
    basename = os.path.basename(path)
    image_num = os.path.splitext(basename)[0]

    # Find the person this image belongs to
    person_id = image_to_person.get(image_num)

    if person_id is not None:
        all_images = id2file[person_id]
        if len(all_images) > 1:
            # Pick a different image
            other_images = [str(x) for x in all_images if str(x) != image_num]
            paired = random.choice(other_images)
        else:
            # Only one image available
            paired = image_num
    else:
        # Image number not found in JSON
        paired = image_num

    pairs.append((image_num, paired))

# Save results
with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_num", "paired_num"])
    writer.writerows(pairs)

print(f"Saved {len(pairs)} pairs to {output_csv}")
