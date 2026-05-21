
import argparse
import os
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import pickle
import logging

import slowfast.utils.checkpoint as cu
from slowfast.config.defaults import get_cfg, assert_and_infer_cfg
from slowfast.models import build_model
from slowfast.datasets import utils as sf_data_utils

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def parse_frame_ranges(start_file, end_file):
    """Parses '00001.jpg' to int 1."""
    try:
        s = int(os.path.splitext(start_file)[0])
        e = int(os.path.splitext(end_file)[0])
        return s, e
    except ValueError:
        return 0, 0

def load_clip_frames(video_root, video_id, start_frame, end_frame, num_frames=32, sampling_rate=2):
    """
    Loads a specific clip from video_root/video_id/ based on frame numbers.
    """
    # Assuming standard structure: video_root/video_id/xxxxxx.jpg
    # Handle both jpg and png
    
    # 1. Generate expected filenames
    # MECCANO images are 0-padded to 5 digits usually, or depends on extraction
    # Let's find the format by looking at the directory first
    vid_path = Path(video_root) / video_id
    
    if not vid_path.exists():
        # Fallback: maybe video_root IS the video directory (if user provided specific path)
        if Path(video_root).name == video_id or (not any(p.is_dir() for p in Path(video_root).iterdir())):
             vid_path = Path(video_root)
        else:
            logger.warning(f"Video dir not found: {vid_path}")
            return None, 0

    # Collect valid frame indices
    # To match SlowFast sampling:
    # 1. Get raw candidate indices in the clip
    raw_indices = np.arange(start_frame, end_frame + 1, sampling_rate)
    
    if len(raw_indices) == 0:
        return None, 0
        
    # 2. Adjust to fixed size num_frames
    if len(raw_indices) >= num_frames:
        # Center crop temporally
        start_idx = (len(raw_indices) - num_frames) // 2
        batch_indices = raw_indices[start_idx : start_idx + num_frames]
    else:
        # Loop pad
        needed = num_frames - len(raw_indices)
        # simplistic padding: repeat last
        padding = np.full(needed, raw_indices[-1])
        batch_indices = np.concatenate([raw_indices, padding])
        
    # 3. Load Frames
    frames_list = []
    
    # Check extensions
    ext = ".jpg"
    # Basic check for extension in the folder
    if not (vid_path / f"00001{ext}").exists():
        if (vid_path / f"00001.png").exists():
            ext = ".png"
            
    for idx in batch_indices:
        # int(idx) handles the numpy type
        fname = f"{int(idx):05d}{ext}"
        fpath = vid_path / fname
        
        if not fpath.exists():
            # Try flexible reading if strict fails
            # duplicate previous or black frame
            if len(frames_list) > 0:
                frames_list.append(frames_list[-1])
            else:
                frames_list.append(np.zeros((224,224,3), dtype=np.uint8))
            continue
            
        try:
            frames_list.append(np.asarray(Image.open(fpath).convert("RGB")))
        except Exception as e:
            logger.error(f"Error reading {fpath}: {e}")
            if len(frames_list) > 0:
                frames_list.append(frames_list[-1])
            else:
                frames_list.append(np.zeros((224,224,3), dtype=np.uint8))
                
    if not frames_list:
        return None, 0

    frames = torch.from_numpy(np.stack(frames_list)).float()
    return frames, len(raw_indices)


def extract_features(model, cfg, frames_tensor, device):
    """Extrae features pre-logits usando el modelo."""
    
    # Normalización
    frames = frames_tensor / 255.0
    mean = torch.tensor(cfg.DATA.MEAN).view(1, 1, 1, 3)
    std = torch.tensor(cfg.DATA.STD).view(1, 1, 1, 3)
    frames = (frames - mean) / std
    
    # Permutar a C T H W
    frames = frames.permute(3, 0, 1, 2)  # (C, T, H, W)
    
    # Resize a TEST_CROP_SIZE
    crop_size = cfg.DATA.TEST_CROP_SIZE
    frames_permuted = frames.permute(1, 0, 2, 3)  # (T, C, H, W)
    frames_permuted = F.interpolate(
        frames_permuted, size=(crop_size, crop_size), 
        mode='bilinear', align_corners=False
    )
    frames = frames_permuted.permute(1, 0, 2, 3)  # (C, T, H, W)
    
    # Pack pathways (slow + fast)
    inputs = sf_data_utils.pack_pathway_output(cfg, frames)
    inputs = [x.unsqueeze(0).to(device) for x in inputs]  # Add batch dim
    
    # Hook para capturar features (entrada a projection)
    captured = {}
    def hook_fn(module, input, output):
        captured['features'] = input[0].detach().cpu().numpy()
    
    h = model.head.projection.register_forward_hook(hook_fn)
    
    # Forward pass
    with torch.no_grad():
        logits = model(inputs)
    
    h.remove()
    
    return {
        'features': captured.get('features'),  # (1, feature_dim)
        'logits': logits.cpu().numpy(),        # (1, num_classes)
        'predictions': np.argmax(logits.cpu().numpy(), axis=-1)[0]
    }


def main():
    parser = argparse.ArgumentParser(description="Extract MECCANO features per action clip")
    parser.add_argument("--cfg", required=True, help="Config YAML path")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint .pyth path")
    parser.add_argument("--video_dir", required=True, help="Root dir containing video folders (e.g. /workspace/data)")
    parser.add_argument("--annotations_csv", required=True, help="Path to MECCANO annotations CSV")
    parser.add_argument("--output", default="/workspace/outputs/meccano_features", help="Output directory")
    parser.add_argument("--video_id_filter", default=None, help="Process only this video_id (e.g. 0008)")
    parser.add_argument("--cpu", action="store_true", help="Use CPU")
    args = parser.parse_args()
    
    # Setup
    cfg = get_cfg()
    cfg.merge_from_file(args.cfg)
    cfg.TEST.CHECKPOINT_FILE_PATH = args.checkpoint
    cfg.NUM_GPUS = 0 if args.cpu else 1
    cfg = assert_and_infer_cfg(cfg)
    
    device = torch.device('cpu' if args.cpu else 'cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load model
    model = build_model(cfg).eval().to(device)
    cu.load_test_checkpoint(cfg, model)
    logger.info("✓ Model loaded")
    
    # Load Annotations
    df = pd.read_csv(args.annotations_csv)
    
    # Normalize video_id to string and zfill just in case
    # If pandas reads as int (8), we want "0008"
    # If pandas reads as str ("0008"), we keep "0008"
    df['video_id'] = df['video_id'].astype(str).str.zfill(4)
    
    # Filter by video_id if requested
    if args.video_id_filter:
        target_id = str(args.video_id_filter).zfill(4)
        df = df[df['video_id'] == target_id]
        
    logger.info(f"Found {len(df)} action segments to process.")
    
    os.makedirs(args.output, exist_ok=True)
    all_features = {}
    
    # Process each action clip
    for idx, row in df.iterrows():
        video_id = str(row['video_id']).zfill(4)
        action_id = row['action_id']
        start_f, end_f = parse_frame_ranges(str(row['start_frame']), str(row['end_frame']))
        
        unique_key = f"{video_id}_{idx}_{action_id}"
        
        logger.info(f"[{idx+1}/{len(df)}] Processing {unique_key} (Frames {start_f}-{end_f})...")
        
        frames, raw_len = load_clip_frames(
            args.video_dir, video_id, 
            start_f, end_f, 
            cfg.DATA.NUM_FRAMES, cfg.DATA.SAMPLING_RATE
        )
        
        if frames is None:
            logger.warning(f"  Skipping {unique_key} (cannot load frames)")
            continue
            
        result = extract_features(model, cfg, frames, device)
        
        all_features[unique_key] = {
            'video_id': video_id,
            'action_id': action_id,
            'features': result['features'][0],
            'logits': result['logits'][0],
            'prediction': int(result['predictions']),
            'num_frames': raw_len
        }

    # Save results
    output_pkl = os.path.join(args.output, "meccano_features_actions.pkl")
    with open(output_pkl, 'wb') as f:
        pickle.dump(all_features, f)
    logger.info(f"\n✓ Saved {len(all_features)} action features to {output_pkl}")

if __name__ == "__main__":
    main()
