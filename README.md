# TFG MECCANO — Action recognition with multimodal fusion

Code for my Bachelor's Thesis *Modeling Human-Object Interactions* (University of Alicante, 2026, graded 10/10 with Honours). [Thesis in RUA](https://rua.ua.es/entities/publication/e70fed04-8000-40e7-9815-e4cc33ce3120)

An extended version of this work is under review at IEEE FG 2027 ([arXiv:2611.07673](https://arxiv.org/abs/2611.07673)). The code for the paper will be released upon acceptance.

Action recognition on the MECCANO dataset by fusing video embeddings (SlowFast), object embeddings (crops + classes + position) and affordance embeddings (Gemini), classified with an MLP. The experiments sweep frame selection strategies × affordance types × fusion modes.

## Prerequisites

- MECCANO dataset mounted at `/datasets` (active object annotations, action CSVs and active object frames).
- SlowFast checkpoint `SLOWFAST_8x8_R50_RGB_MECCANO.pyth`: download it from the official MECCANO repository and place it in `src/`. It is used to extract the video embeddings.
- Video embeddings in `outputs/prueba_videos_val/embeddings_by_video/`. They are computed beforehand with SlowFast (`slowfast/tools/extract_meccano_features.py`); the orchestrator assumes they already exist.
- A Gemini API key (only needed to generate affordances).

## Running Docker

```bash
bash scripts/run_docker.sh
docker attach tfg_meccano_
cd /workspace
```

## Running the experiments

Experiments are orchestrated by `scripts/run_single_seed_fusion_experiments.sh`. The MLP runs over all fusion modes automatically. Results are saved in `outputs/experiment_runs/<TIMESTAMP>/` (`summary.csv`, `summary_all_seeds.csv`, `logs/`).

**1) Without affordances, all frame selection strategies:**

```bash
for F in uniform_sampling high_variability progressive_discovery maximize_transitions; do
  RUN_AFFORDANCES=0 RUN_EMBEDDINGS=1 RUN_FUSE=1 RUN_MLP=1 FRAMES=$F \
  bash scripts/run_single_seed_fusion_experiments.sh
done
```

**2) With affordances, only for `maximize_transitions`:**

```bash
RUN_AFFORDANCES=1 RUN_EMBEDDINGS=1 RUN_FUSE=1 RUN_MLP=1 FRAMES=maximize_transitions \
AFFORDANCE_TYPES="text_only text_plus_crop text_plus_full_frame_only text_plus_full_frame_and_crop" \
AFFORDANCE_WORKERS=8 \
bash scripts/run_single_seed_fusion_experiments.sh
```

In both cases `RUN_EMBEDDINGS=1 RUN_FUSE=1` is required, because the embeddings with and without affordances are different.

## Acknowledgements

This work uses the [MECCANO dataset](https://iplab.dmi.unict.it/MECCANO/) and its SlowFast checkpoint.

## Author

Raúl Boix-Aldeguer — Bachelor's Thesis at the 3D Perception Lab, University of Alicante. Supervised by José García-Rodríguez and David Ortiz-Pérez.
