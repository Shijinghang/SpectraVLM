# Reproducing SpectraVLM

Run commands from the repository root. [Environment versions](environment.json) record the manuscript runtimes. Installation for GPU inference is in the [README](../README.md). For CPU-only table reproduction, install `requirements.txt`.

## Frozen predictions and tables

The table builder can render the main comparison and SDSS appendix directly from the aggregate reference metrics included here.

```bash
python paper_results/support/build_main_results_table.py
```

Generated tables go to `results/paper_reproduction/`. The [reference tables](../paper_results/reference/) are the manuscript snapshots. Main-task redshift statistics restrict the sample to correctly classified galaxies or quasars with a numerical redshift. Classification uses the entire evaluation cohort. The generic runtime scorer `scripts/score.py` also computes unconditioned redshift statistics for verification.

For source-level verification, download the frozen reproducibility snapshot at commit `9c32670fbfcb8ef4f9ec813382d92f415baa7c88`. The dataset's default branch is the sample distribution. From the code checkout, run:

```bash
hf download sjh11/SpectraVLM-Data --repo-type dataset \
  --revision 9c32670fbfcb8ef4f9ec813382d92f415baa7c88 \
  --include image_shards.json 'data/test/**' 'results/**' \
  --local-dir ../spectravlm-artifacts
python scripts/prepare_dataset.py ../spectravlm-artifacts --skip-images --skip-specialists
```

This installs the original labels and predictions, public metadata, and the evaluation-time parser snapshot under the paths below.

```text
data/test/multisurvey_v2/<view>/
results/multisurvey_v2_all_epoch3/evaluation/<condition>/
results/table2_baselines_v2/<model>/<condition>/
```

The [recorded source hashes](../paper_results/support/correct_class_redshift_metrics.json) give the exact file locations, including all baseline prediction paths. The script resolves test paths relative to this checkout using the frozen configuration. It verifies original prediction and label hashes, recomputes 16 conditions, and compares each with the manuscript reference.

```bash
python paper_results/support/recompute_correct_class_redshifts.py
python paper_results/support/build_main_results_table.py
python paper_results/support/build_prediction_results.py
```

The paper's [extension metrics](../paper_results/reference/extension_metrics.json) use the explanation-requesting protocol. The [human evidence review](../paper_results/reference/evidence_review.json) is an author-reported aggregate of 476 correct out of 500. Reproducing individual human judgments requires the case-level labels.

## Training and benchmark inference

For training and new inference, download the same fixed revision without the `--include` filter and run the preparation command without the skip options. It installs the original JSON, token checks and numeric baselines, then verifies and extracts the image archives under `data/images/`. See the [data guide](data.md).

For the paper configuration, install the compatible FlashAttention 2 build as well as `flash-linear-attention==0.4.0` and `causal-conv1d==1.5.3.post1`. The manuscript used FlashAttention 2.7.4.post1 with PyTorch 2.6.0/CUDA 12.4 on A100 GPUs. The single-example inference command in the README uses PyTorch SDPA.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run --standalone \
  --nproc-per-node=4 scripts/train.py --config configs/train_paper.json
python scripts/evaluate.py --config configs/eval_paper/desi_joint.json --gpus 0,1,2,3
python scripts/evaluate_extensions.py --config configs/eval_paper/extensions_explanation.json
```

The training recipe uses four devices, two samples per device and 12 accumulation steps. The best validation checkpoint is written to `results/spectravlm_retrain/training/best_checkpoint/`. Evaluation defaults to the released adapter path. To evaluate a retrained checkpoint, set `checkpoint` and a fresh `output` in a copy of an evaluation config.

The base-model comparison runs with `scripts/evaluate_table2_base.py --view DESI --gpus 0,1,2,3`. For AstroCLIP and AION, use the upstream repositories at the source commits below, install them into a compatible environment, and place their official weights and the corresponding download manifest files under `models/specialists/<name>/`.

| Baseline | Source commit | Weights |
| --- | --- | --- |
| AstroCLIP | [e129576](https://github.com/PolymathicAI/AstroCLIP/tree/e129576a16bccd25a2794be21fab34d05c608661) | [Pinned manifest](../configs/pretrained/astroclip.json) |
| AION | [db7fba6](https://github.com/PolymathicAI/AION/tree/db7fba6df53b605e3a1a58b7f52fc33bfaaa96d3) | [Pinned manifest](../configs/pretrained/aion-base.json) |

With the frozen specialist data cache under `data/baselines/multisurvey_v2/`, run `python scripts/train_table2_specialist.py tokenize` if the AION token cache needs building. Then run `python scripts/train_table2_specialist.py train --model astroclip` and the same command with `--model aion`. The [baseline configuration](../configs/table2_baselines_v2.json) records the training and inference settings. Both upstream code licenses are included in [licenses](../licenses/).

## Local checks

```bash
PYTHONPATH=code/spectral_llm:scripts python -m pytest -q tests
```

The collator and loss tests use PyTorch, Transformers and PEFT. The rendering and scoring tests run on CPU.
