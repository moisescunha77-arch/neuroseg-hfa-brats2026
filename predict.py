#!/usr/bin/env python
"""
NeuroSeg HFA - BraTS 2026 Task 1
Entrypoint de inferencia do container.

Input : /input/BraTS-MET-XXXXX-XXX/{*-t1c.nii.gz, *-t1n.nii.gz, *-t2f.nii.gz, *-t2w.nii.gz}
Output: /output/BraTS-MET-XXXXX-XXX.nii.gz   (FLAT, sem subpastas)

Regras de ouro implementadas aqui:
  1. A ordem dos canais (_0000.._0003) e derivada do dataset.json DO MODELO,
     nunca chutada. Trocar t1c com t1n nao gera erro -- gera segmentacao ruim.
  2. O modelo e carregado UMA vez e reutilizado em todos os casos.
  3. Nada de rede: tudo ja esta dentro da imagem.
"""

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch

INPUT_DIR = Path(os.environ.get("INPUT_DIR", "/input"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/output"))
RESULTS_DIR = Path(os.environ.get("nnUNet_results", "/opt/nnunet/results"))
TMP_DIR = Path("/tmp/nnunet_in")

DATASET = os.environ.get("NNUNET_DATASET", "Dataset126_BraTS2026Task1_BrainMets")
TRAINER_DIR = os.environ.get("NNUNET_TRAINER_DIR", "nnUNetTrainer__nnUNetPlans__3d_fullres")
CHECKPOINT = os.environ.get("NNUNET_CHECKPOINT", "checkpoint_final.pth")
FOLDS = tuple(int(f) for f in os.environ.get("NNUNET_FOLDS", "0,1,2,3,4").split(",") if f.strip() != "")
USE_TTA = os.environ.get("NNUNET_TTA", "1") == "1"

MODEL_DIR = RESULTS_DIR / DATASET / TRAINER_DIR


def log(msg):
    print(f"[NeuroSeg] {msg}", flush=True)


def build_channel_map():
    """Le channel_names do dataset.json e devolve {indice_int: token_modalidade}."""
    ds_json = MODEL_DIR / "dataset.json"
    if not ds_json.is_file():
        log(f"ERRO: dataset.json nao encontrado em {ds_json}")
        sys.exit(1)
    with open(ds_json) as f:
        ds = json.load(f)
    channels = ds.get("channel_names") or ds.get("modality")
    if not channels:
        log("ERRO: dataset.json sem 'channel_names'.")
        sys.exit(1)

    # normaliza nomes: T1CE/t1ce/T1Gd -> t1c ; FLAIR -> t2f ; etc.
    alias = {
        # pos-contraste
        "t1c": "t1c", "t1ce": "t1c", "t1gd": "t1c", "t1post": "t1c", "t1cw": "t1c",
        # nativo (pre-contraste)  -- "T1W" do seu dataset.json cai aqui
        "t1": "t1n", "t1n": "t1n", "t1w": "t1n", "t1pre": "t1n", "t1native": "t1n",
        # T2
        "t2": "t2w", "t2w": "t2w",
        # FLAIR
        "flair": "t2f", "t2f": "t2f", "t2flair": "t2f", "t2fw": "t2f",
    }
    cmap = {}
    for idx, name in channels.items():
        key = re.sub(r"[^a-z0-9]", "", str(name).lower())
        if key not in alias:
            log(f"ERRO: canal '{name}' (indice {idx}) nao reconhecido. Ajuste o dicionario 'alias'.")
            sys.exit(1)
        cmap[int(idx)] = alias[key]

    log(f"Mapa de canais lido do dataset.json: {cmap}")
    if len(cmap) != 4:
        log(f"AVISO: esperados 4 canais, encontrados {len(cmap)}.")
    return cmap


def find_modality(case_dir: Path, token: str):
    """Acha o arquivo da modalidade dentro da pasta do caso, sem depender do prefixo exato."""
    pat = re.compile(rf"[-_]{token}\.nii(\.gz)?$", re.IGNORECASE)
    hits = [p for p in case_dir.iterdir() if pat.search(p.name)]
    if not hits:  # fallback: token em qualquer lugar do nome
        hits = [p for p in case_dir.iterdir()
                if token in p.name.lower() and p.name.lower().endswith((".nii", ".nii.gz"))]
    return hits[0] if hits else None


def main():
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True)

    if not torch.cuda.is_available():
        log("AVISO: CUDA indisponivel -- rodando em CPU (so para teste de encanamento).")
    else:
        log(f"GPU: {torch.cuda.get_device_name(0)} "
            f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")

    cmap = build_channel_map()

    cases = sorted([d for d in INPUT_DIR.iterdir() if d.is_dir()])
    if not cases:
        log(f"ERRO: nenhuma pasta de caso encontrada em {INPUT_DIR}")
        sys.exit(1)
    log(f"{len(cases)} casos encontrados.")

    # --- monta lista de entradas no formato do nnU-Net ---
    list_of_lists, out_truncated, case_ids = [], [], []
    for case_dir in cases:
        cid = case_dir.name
        files = []
        ok = True
        for idx in sorted(cmap):
            src = find_modality(case_dir, cmap[idx])
            if src is None:
                log(f"ERRO: caso {cid} sem modalidade '{cmap[idx]}' -- pulando caso.")
                ok = False
                break
            dst = TMP_DIR / f"{cid}_{idx:04d}.nii.gz"
            try:
                os.symlink(src, dst)          # /input e read-only: symlink evita copiar
            except OSError:
                shutil.copy2(src, dst)
            files.append(str(dst))
        if not ok:
            continue
        list_of_lists.append(files)
        out_truncated.append(str(OUTPUT_DIR / cid))   # sem extensao: nnU-Net adiciona .nii.gz
        case_ids.append(cid)

    log(f"{len(list_of_lists)} casos prontos para inferencia.")
    log(f"Folds={FOLDS} | TTA(mirroring)={USE_TTA} | checkpoint={CHECKPOINT}")

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=USE_TTA,
        perform_everything_on_device=torch.cuda.is_available(),
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(MODEL_DIR), use_folds=FOLDS, checkpoint_name=CHECKPOINT
    )
    log(f"Modelo carregado em {time.time() - t0:.0f}s. Iniciando predicao...")

    predictor.predict_from_files(
        list_of_lists,
        out_truncated,
        save_probabilities=False,
        overwrite=True,
        num_processes_preprocessing=2,
        num_processes_segmentation_export=2,
        num_parts=1,
        part_id=0,
    )

    # --- sanidade do output: flat, um .nii.gz por caso ---
    produced = sorted(p.name for p in OUTPUT_DIR.glob("*.nii.gz"))
    missing = [c for c in case_ids if f"{c}.nii.gz" not in produced]
    for sub in OUTPUT_DIR.iterdir():
        if sub.is_dir():
            log(f"AVISO: subpasta em /output ({sub.name}) -- REMOVENDO (invalida a submissao).")
            shutil.rmtree(sub)
        elif not sub.name.endswith(".nii.gz"):
            log(f"Removendo arquivo extra de /output: {sub.name}")
            sub.unlink()
    elapsed = time.time() - t0
    log(f"Concluido: {len(produced)}/{len(case_ids)} mascaras em {elapsed / 60:.1f} min "
        f"({elapsed / max(len(case_ids), 1):.0f}s por caso).")
    if missing:
        log(f"ERRO: casos sem output: {missing}")
        sys.exit(1)


if __name__ == "__main__":
    main()
