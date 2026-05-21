#!/usr/bin/env python3
import json
from pathlib import Path

from PIL import Image


def main() -> None:
    # Rutas absolutas fijas, como indicaste:
    ann_path = Path("/datasets/MECCANO_active_objects_annotations/instances_meccano_train.json")
    frames_dir = Path("/datasets/MECCANO_active_object_frames/active_object_frames")
    output_dir = Path("/workspace/generate_embeddings/output/crops")

    print(f"Using annotation file: {ann_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    with ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = {c["id"]: c["name"] for c in data.get("categories", [])}

    if not images:
        raise RuntimeError("No images found in annotation file.")

    saved = 0

    for img_meta in images:
        image_id = img_meta.get("id")
        file_name = img_meta.get("file_name")
        if file_name is None:
            continue

        # "02_03771.jpg" → video_id = "02"
        video_id = Path(file_name).stem.split("_")[0]
        video_dir = output_dir / video_id
        video_dir.mkdir(parents=True, exist_ok=True)

        image_path = frames_dir / file_name
        if not image_path.exists():
            continue

        image_annotations = [a for a in annotations if a.get("image_id") == image_id]
        if not image_annotations:
            continue

        img = Image.open(image_path).convert("RGB")
        width, height = img.size
        print(f"Using image {file_name} (image_id={image_id}), annotations={len(image_annotations)}")

        for ann in image_annotations:
            bbox = ann.get("bbox")
            if not bbox or len(bbox) != 4:
                continue

            x, y, w, h = bbox
            left = max(0, int(round(x)))
            top = max(0, int(round(y)))
            right = min(width, int(round(x + w)))
            bottom = min(height, int(round(y + h)))

            if right <= left or bottom <= top:
                continue

            crop = img.crop((left, top, right, bottom))
            category_name = categories.get(ann.get("category_id"), "unknown")
            crop_name = f"{image_id}_{ann.get('id')}_{category_name}.jpg"
            crop.save(video_dir / crop_name, format="JPEG", quality=95)
            saved += 1

    print(f"Saved {saved} crops to {output_dir}")


if __name__ == "__main__":
    main()