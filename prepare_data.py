import os
import shutil

source_root = "data/kaggle_3m"
image_out = "data/images"
mask_out = "data/masks"

# Create output directories (exist_ok=True prevents errors if they already exist)
os.makedirs(image_out, exist_ok=True)
os.makedirs(mask_out, exist_ok=True)


for folder in os.listdir(source_root):
    folder_path = os.path.join(source_root, folder)
    if os.path.isdir(folder_path):
        for file in os.listdir(folder_path):
            if file.endswith(".tif"):
                full_path = os.path.join(folder_path, file)

                if "_mask" in file:
                    shutil.copy(full_path, os.path.join(mask_out, file))
                else:
                    shutil.copy(full_path, os.path.join(image_out, file))

print("Veriler images ve masks klasörüne taşındı!")
