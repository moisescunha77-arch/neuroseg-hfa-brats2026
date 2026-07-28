# NeuroSeg HFA - BraTS 2026 Task 1 (Brain Metastases)
# Base: PyTorch 2.4 + CUDA 12.4 (compativel com A10G / sm_86 e com o limite CUDA <= 13.0)
FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    nnUNet_raw=/opt/nnunet/raw \
    nnUNet_preprocessed=/opt/nnunet/preprocessed \
    nnUNet_results=/opt/nnunet/results \
    nnUNet_compile=0 \
    OMP_NUM_THREADS=1

# nnU-Net v2 (fixe a versao que voce usou no treino, se souber qual e)
RUN pip install --no-cache-dir nnunetv2 SimpleITK nibabel

RUN mkdir -p /opt/nnunet/raw /opt/nnunet/preprocessed /opt/nnunet/results /input /output

# Checkpoints: copie a pasta do modelo para dentro da imagem.
# Estrutura esperada no build context:
#   ./model/Dataset126_BraTS2026Task1_BrainMets/nnUNetTrainer__nnUNetPlans__3d_fullres/
#       ├── dataset.json
#       ├── plans.json
#       ├── fold_0/checkpoint_final.pth
#       ├── fold_1/checkpoint_final.pth
#       ├── fold_2/checkpoint_final.pth
#       ├── fold_3/checkpoint_final.pth
#       └── fold_4/checkpoint_final.pth
COPY model/ /opt/nnunet/results/

COPY predict.py /opt/algorithm/predict.py

# Parametros ajustaveis em teste (nao dependem de rede)
ENV NNUNET_FOLDS="0,1,2,3,4" \
    NNUNET_TTA="1" \
    NNUNET_CHECKPOINT="checkpoint_final.pth"

ENTRYPOINT ["python", "/opt/algorithm/predict.py"]
