# NeuroSeg HFA — BraTS 2026 Task 1 (Brain Metastases)

Source code for the **NeuroSeg HFA** submission to Task 1 (Pre- and
Post-Treatment Brain Metastases Segmentation) of the
[BraTS 2026 Challenge](https://www.synapse.org/brats2026).

This repository accompanies the short paper *"Beyond Aggregate Dice:
Size-Stratified Failure Analysis of an nnU-Net Baseline for Brain Metastasis
Segmentation"* (M. da Costa Cunha, M. M. C. Daemon de Oliveira; Hospital das
Forças Armadas, Brasília, Brazil).

## Method summary

The submission is a **default nnU-Net v2 five-fold ensemble**, used without
architectural modification. The paper's contribution is not a new architecture
but a systematic, per-case characterization of where such a baseline fails
(small-lesion under-detection and resection-cavity over-prediction).

- **Framework:** nnU-Net v2 (`nnunetv2`)
- **Dataset:** `Dataset126_BraTS2026Task1_BrainMets`
- **Configuration:** `3d_fullres`, `nnUNetTrainer__nnUNetPlans`
- **Ensemble:** 5 folds (`fold_0`–`fold_4`) + test-time augmentation (mirroring)
- **Post-processing:** none

### Input channel mapping

nnU-Net reads channels by index; the mapping below is recorded in the model's
`dataset.json` and is read at inference time rather than assumed from filename
order.

| nnU-Net index | BraTS suffix | Sequence                 |
|:-------------:|:------------:|--------------------------|
| `_0000`       | `-t1n`       | native T1-weighted       |
| `_0001`       | `-t1c`       | post-contrast T1-weighted|
| `_0002`       | `-t2w`       | T2-weighted              |
| `_0003`       | `-t2f`       | T2-FLAIR                 |

## Repository contents

| File           | Purpose                                                        |
|----------------|---------------------------------------------------------------|
| `Dockerfile`   | Builds the inference container submitted to the challenge.     |
| `predict.py`   | Inference entry point: runs the 5-fold ensemble + TTA and writes a flat `/output`. |
| `README.md`    | This file.                                                     |

## Container

The container follows the BraTS 2026 execution contract:

- reads each case folder under `/input` (read-only),
- writes one `.nii.gz` prediction per case **directly** to `/output` as a flat
  structure (no sub-folders),
- runs fully offline (no network access), with all fold checkpoints embedded in
  the image.

The submitted image is available on the challenge registry as:

```
docker.synapse.org/syn75126700/neuroseg-hfa:v2
```

### Build

```bash
docker build -t neuroseg-hfa:v2 .
```

### Run (local test)

```bash
docker run --rm --network none --gpus all \
  --volume /PATH/TO/INPUT:/input:ro \
  --volume /PATH/TO/OUTPUT:/output:rw \
  --memory=48G --shm-size=16G \
  neuroseg-hfa:v2
```

Inference was validated at approximately 23 s per case (full 5-fold ensemble
with TTA) on a single 24 GB GPU, matching the memory class of the challenge's
NVIDIA A10G evaluation hardware.

## Model checkpoints

The trained fold checkpoints are **not** stored in this repository (size). They
are embedded in the submitted Docker image and archived separately. See the
paper for training details (5-fold cross-validation, 1000 epochs per fold,
RTX 4090 cloud instances, CUDA 13.0, PyTorch 2.11.0).

## Reproducing training

Training uses the standard nnU-Net v2 pipeline with no custom code:

```bash
nnUNetv2_plan_and_preprocess -d 126 --verify_dataset_integrity
nnUNetv2_train 126 3d_fullres 0
nnUNetv2_train 126 3d_fullres 1
nnUNetv2_train 126 3d_fullres 2
nnUNetv2_train 126 3d_fullres 3
nnUNetv2_train 126 3d_fullres 4
```

(Only the challenge-provided BraTS 2026 data was used for training, per the
challenge rules.)

## Citation

If you refer to this work, please cite the short paper and acknowledge the
BraTS challenge data source:

> Data used in this publication were obtained as part of the Challenge project
> through Synapse ID (syn74274097).

## License

See [`LICENSE`](LICENSE). The submitted container is made available under the
Apache 2.0 license, consistent with the BraTS 2026 challenge terms.
