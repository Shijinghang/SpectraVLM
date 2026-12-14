# SpectraVLM

SpectraVLM classifies astronomical objects and estimates extragalactic redshifts from optical spectrum plots, catalog measurements, or both. It can return observational evidence and an explanation. The same checkpoint supports supervised C IV broad absorption line (BAL) identification and broad Hβ changing-look diagnostics.

![SpectraVLM training and evaluation overview](docs/overview.png)

The manuscript uses Qwen3.5-9B fine-tuned for three epochs on 86,430 training QA pairs with 4,510 validation QA pairs. The released configuration corresponds to validation-selected step 2703 and includes language LoRA and the trained visual encoder and merger. See [checkpoint provenance](configs/pretrained/spectravlm.json).

## Quick start

Use Python 3.10 and a CUDA GPU with BF16 support. From the repository root, create a virtual environment and install the CPU dependencies, CUDA PyTorch and model runtime. These commands use the CUDA 12.4 PyTorch build tested for the manuscript.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt -r requirements-gpu.txt
python -m pip install huggingface_hub
hf download Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --local-dir models/Qwen3.5-9B
```

Place the SpectraVLM adapter in `models/SpectraVLM-9B/`. From the code checkout in a local release bundle, the adapter is at `../model/SpectraVLM-9B/`. Pass its path with `--checkpoint` or place it in the default directory above.

```bash
python scripts/predict.py --images examples/desi_quasar.png
python scripts/predict.py --images examples/desi_quasar.png \
  --messages examples/desi_quasar_messages.json
```

The DESI example is an illustrative training spectrum. Expect a `QSO` classification and a redshift near 4.08. For image and catalog inference, pass both `--images` and `--messages`. For catalog-only inference, supply a conversation with the measurements in the user turn. For two-epoch inference, list the images in chronological order, unless the evaluation explicitly reverses their order, and supply the changing-look conversation.

Browse the [training, validation and test samples](https://huggingface.co/datasets/sjh11/SpectraVLM-Data). See the [reproduction guide](docs/reproduce.md) for data layout, training, benchmark inference, and rebuilding the manuscript tables. The [data guide](docs/data.md) documents the corpus and survey sources.

## Citation and licensing

Citation metadata is in [CITATION.cff](CITATION.cff). This repository uses the [MIT license](LICENSE). The sample observation and the model's input data carry their respective upstream terms. DESI DR1 data are [CC BY 4.0](https://data.desi.lbl.gov/doc/acknowledgments/). See the [data guide](docs/data.md) for attribution and processing details.
