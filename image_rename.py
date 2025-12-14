import os

folder_path = "./datasets/HXQZM_0_0.7/trainA"
for filename in os.listdir(folder_path):
    if os.path.isfile(os.path.join(folder_path, filename)):
        if not filename.startswith("0.1_"):
            os.rename(
                os.path.join(folder_path, filename),
                os.path.join(folder_path, "0.1_" + filename)
            )