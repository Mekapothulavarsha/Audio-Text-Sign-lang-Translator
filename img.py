from PIL import Image
import os

# Load GIF
gif_path = "stressed-ugh.gif"
output_folder = "stressed"

os.makedirs(output_folder, exist_ok=True)

with Image.open(gif_path) as img:
    for frame in range(img.n_frames):
        img.seek(frame)
        img.save(f"{output_folder}/frame_{frame:03d}.png")
