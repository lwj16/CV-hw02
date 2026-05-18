import os
import zipfile
import argparse
import json
from tqdm import tqdm

CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor"
]

def convert_annotation_rows(rows, img_w, img_h):
    yolo_rows = []
    for row in rows:
        if not row.strip():
            continue
        try:
            parts = [v.strip() for v in row.split(",") if v.strip()]
            if len(parts) < 6:
                continue
            x, y, width, height, score, category, *_ = [int(float(value)) for value in parts]
            
            if score == 0:
                continue
            if not (1 <= category <= 10):
                continue
            
            cx = (x + width / 2) / img_w
            cy = (y + height / 2) / img_h
            cw = width / img_w
            ch = height / img_h
            
            yolo_rows.append(f"{category - 1} {cx:.6f} {cy:.6f} {cw:.6f} {ch:.6f}")
        except:
            continue
    return yolo_rows

def prepare_split(zip_file, split_name, output_dir, max_images=None):
    images_dir = os.path.join(output_dir, "images", split_name)
    labels_dir = os.path.join(output_dir, "labels", split_name)
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    img_list = [f for f in zip_file.namelist() if f"VisDrone2019-DET-{split_name}/images/" in f and f.endswith(('.jpg', '.png'))]
    if max_images:
        img_list = img_list[:max_images]
    
    count = 0
    kept_objects = 0
    
    for img_path in tqdm(img_list, desc=f"Processing {split_name}"):
        img_name = os.path.basename(img_path)
        if not img_name: continue
        
        base_name = os.path.splitext(img_name)[0]
        anno_path = img_path.replace("/images/", "/annotations/").replace(".jpg", ".txt").replace(".png", ".txt")
        
        try:
            with zip_file.open(img_path) as f:
                content = f.read()
                with open(os.path.join(images_dir, img_name), "wb") as out:
                    out.write(content)
            
            # Need sizes to normalize. We can use a simple way (skip if can't get) or extract.
            # For VisDrone DET, sizes are often consistent or in files.
            # Standard way is to open image.
            from PIL import Image
            import io
            with Image.open(io.BytesIO(content)) as img:
                w, h = img.size
                
            with zip_file.open(anno_path) as f:
                rows = f.read().decode("utf-8").splitlines()
                yolo_rows = convert_annotation_rows(rows, w, h)
                
            if yolo_rows:
                with open(os.path.join(labels_dir, f"{base_name}.txt"), "w") as out:
                    out.write("\n".join(yolo_rows))
                count += 1
                kept_objects += len(yolo_rows)
        except:
            continue
            
    return {"images": count, "kept_objects": kept_objects}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-images", type=int)
    args = parser.parse_args()
    
    with zipfile.ZipFile(args.archive, 'r') as zip_file:
        summary = {}
        for split in ["train", "val", "test-dev"]:
            s_key = "test" if "test" in split else split
            summary[s_key] = prepare_split(zip_file, split, args.output_dir, args.max_images)
            
        with open(os.path.join(args.output_dir, "dataset_summary.json"), "w") as f:
            json.dump(summary, f, indent=4)
            
        yaml_content = f"""path: {os.path.abspath(args.output_dir)}
train: images/train
val: images/val
test: images/test

names:
"""
        for i, name in enumerate(CLASS_NAMES):
            yaml_content += f"  {i}: {name}\n"
            
        with open(os.path.join(args.output_dir, "data.yaml"), "w") as f:
            f.write(yaml_content)

if __name__ == "__main__":
    main()
