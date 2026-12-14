# Data

The frozen training split has 86,430 QA pairs across 59,519 object groups. The validation split has 4,510 QA pairs across 1,996 groups. Task views include spectrum-only, image plus catalog, catalog-only, BAL, and two-epoch changing-look examples. All observations and input views of an object stay in the same partition.

| Benchmark | Test cohort |
| --- | --- |
| DESI | 14,744 objects across three paired input views |
| LAMOST | 13,002 spectrum-only objects, with a 12,565-object catalog-matched subset for the three-way comparison |
| SDSS | 12,914 objects for spectrum-only transfer |
| BAL | 500 QSO spectra under three prompt conditions |
| Changing-look | 78 pairs with additional reversal and same-epoch controls |

The [sample dataset](https://huggingface.co/datasets/sjh11/SpectraVLM-Data) provides train, validation and test Parquet files. The test split has one row per distinct request, and `evaluation_views` selects each manuscript protocol. The [reproduction guide](reproduce.md) pins the artifact snapshot used by the scripts in this repository.

## Local layout

`data/train/multisurvey_v2_all/` contains the frozen `train.json`, `val.json`, report, input/source manifests and token verification. A training record stores identifiers, task, modality, images, student messages including the supervised assistant response, and provenance. A benchmark view in `data/test/multisurvey_v2/` keeps test inputs and reference labels in separate files. `data/images/` holds content-addressed plots. See [the evaluation configs](../configs/eval_paper/) for the exact view used in each condition.

The repository contains rendering, acquisition, matching, QA assembly and validation code. Full reconstruction from survey archives requires the source catalogs, object selections and retained intermediate manifests or raw stores named by the configs. The frozen QA serves as the training input and preserves the accepted teacher answers. Calling a teacher again can produce different answers.

- `scripts/render.py` renders LAMOST and SDSS FITS and DESI records from a local LMDB. `scripts/multisurvey/` contains the native acquisition and export pipeline. Charts use the native wavelength grid and flux, wavelength-space Gaussian smoothing with σ = 1.2 Å, 2% wavelength margins and 1536 × 512 pixels. Two-epoch changing-look charts use a common flux scale.
- `scripts/build_multisurvey.py` runs the original multisurvey data stages. `scripts/expand_lamost_training.py` and `scripts/expand_test_sets.py` add the training and test increments. Each entry point lists its stage commands with `--help`. The source catalogs and prior exports are named in `configs/multisurvey_v1.json`, `configs/lamost_expansion_v1.json` and `configs/test_expansion_v1.json`.
- Teacher generation and checks use `scripts/generate_qa.py`, the build stages, and the [prompt files](../prompts/). To run a new teacher request, set the endpoint and model in a copy of the teacher configuration and use its environment variable for the credential.
- `scripts/prepare_table2_spectra.py` reconstructs the specialist inputs from the native sources and the retained image-to-source mapping, including the pixel mask and repair choices. The specialist data cache is the input for direct baseline reproduction.

## Survey attribution

The included example is a rendered DESI DR1 spectrum of TARGETID `39627748590752832`. The rendering preserves the native spectral coverage with the plot processing described above. Cite the DESI Collaboration's DR1 paper when reusing the example. [DESI DR1 license, citation and acknowledgments](https://data.desi.lbl.gov/doc/acknowledgments/).

The training and benchmark source manifests identify DESI DR1, LAMOST DR11 v2.0, SDSS and the matched catalog releases per input. Original survey material retains its source terms. [LAMOST data use](https://www.lamost.org/policies/data_policy.html), [SDSS data and image use](https://sdss.org/collaboration/image-use-policy/), [Legacy Surveys acknowledgments](https://www.legacysurvey.org/acknowledgment/).
