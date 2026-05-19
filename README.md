# Assay-Aware BindingDB

Assay-Aware BindingDB augments protein–ligand binding-affinity records with structured experimental context extracted from the scientific literature. The repository contains the two-stage extraction pipeline and the downstream context-conditioned binding-affinity prediction model described in the paper.

The dataset covers four assay types:

- **ITC** — Isothermal Titration Calorimetry
- **SPR** — Surface Plasmon Resonance
- **FPA** — Fluorescence Polarization Anisotropy
- **RBA** — Radioligand Binding Assay

For each PMID, the extraction agent reads the associated paper and supplementary material, locates the relevant assay paragraphs, and converts the recovered experimental context into an assay-specific JSON record.


## Download data

Run the following commands from the repository root:

```bash
mkdir -p bindingdb

wget -O BindingDB_itc_data.tar.gz \
  'https://zenodo.org/records/21628064/files/BindingDB_itc_data.tar.gz?download=1'
tar -xzf BindingDB_itc_data.tar.gz
mv BindingDB/itc bindingdb/

wget -O BindingDB_spr_data.tar.gz \
  'https://zenodo.org/records/21628064/files/BindingDB_spr_data.tar.gz?download=1'
tar -xzf BindingDB_spr_data.tar.gz
mv BindingDB/spr bindingdb/

wget -O BindingDB_rba_data.tar.gz \
  'https://zenodo.org/records/21628064/files/BindingDB_rba_data.tar.gz?download=1'
tar -xzf BindingDB_rba_data.tar.gz
mv BindingDB/rba bindingdb/

wget -O BindingDB_fpa_data.tar.gz \
  'https://zenodo.org/records/21628064/files/BindingDB_fpa_data.tar.gz?download=1'
tar -xzf BindingDB_fpa_data.tar.gz
mv BindingDB/fpa bindingdb/

wget -O BindingDB_assay_description.tar.gz \
  'https://zenodo.org/records/21629659/files/BindingDB_assay_description.tar.gz?download=1'
tar -xzf BindingDB_assay_description.tar.gz
mv BindingDB_assay_description.tsv bindingdb/

rm -r BindingDB*
```


## Repository layout

```text
.
├── bindingdb/                         # BindingDB inputs and preprocessed model features
├── schema/                            # Assay-specific JSON schemas
│   └── {itc,spr,fpa,rba}_schema.json
├── qwen/                              # Two-stage assay-context extraction
│   ├── agent/                         # Agent, prompts, and PDF/PubMed utilities
│   ├── standardize/                   # Per-assay output standardization
│   └── {itc,spr,fpa,rba}_test_two_step_all.py
├── scripts/train/
│   └── train_AffinityGHead.py         # Context-conditioned affinity-head training
└── src/boltz/                         # Affinity-head model and data module
```


## Two-stage assay-context extraction

The extraction pipeline is implemented in [`qwen/agent/assay_extraction_agent_two_step.py`](qwen/agent/assay_extraction_agent_two_step.py).

1. **Context extraction:** the vision-language model reads the paper and extracts the original paragraphs that describe the target assay.
2. **Structured synthesis:** the model converts the extracted evidence into an assay-specific, schema-aligned JSON record.

The first stage runs once per unique `(PMID, DESCRIPTION)` pair. The resulting paragraph is then reused across all protein–ligand records with the same description. The second stage is text-only, avoiding repeated image processing and allowing a separate text model to be used when desired.

The default model is `Qwen/Qwen3.5-27B`. The pipeline can also search supplementary material available through PubMed Central.

## Run extraction and standardization

The following example runs the ITC pipeline:

```bash
cd qwen

CUDA_VISIBLE_DEVICES=0 nohup python itc_test_two_step_all.py \
  --pdf_dir /path/to/downloaded_papers \
  > itc_extraction_results_two_step_bindingdb.log 2>&1 &
```

Raw outputs are written to:

```text
qwen/{assay}_extraction_results_two_step_bindingdb/<PMID>.json
```

Standardize the extracted ITC records from the repository root:

```bash
cd ..
python qwen/standardize/itc_standardize.py
```

Replace `itc` with `spr`, `fpa`, or `rba` to run the corresponding extraction or standardization script. Standardized records are written to:

```text
qwen/{assay}_extraction_results_two_step_bindingdb_standardized/
```

## Dataset

The extracted Assay-Aware BindingDB dataset is available on [Hugging Face](https://huggingface.co/datasets/anonymousapple/Assay-aware-BindingDB).

## Context-conditioned binding-affinity prediction

The downstream model combines:

- `g`: the pooled protein–ligand interaction representation from Boltz-2.
- `c`: the 4,096-dimensional assay-context embedding produced by the Qwen embedding model.

The preprocessed affinity-model inputs are stored under `bindingdb/`.

Before running the training scripts, place the local `src/boltz` package on `PYTHONPATH`:

```bash
export PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}"
```

### Context-conditioned model: `f(g || c)`

This configuration concatenates the structural and assay-context representations:

```bash
nohup python scripts/train/train_AffinityGHead.py \
  --df_path bindingdb/itc/BindingDB_itc.tsv \
  --target_dir bindingdb/itc/boltz_results_yaml_affinity_input \
  --assay_type itc \
  --g_module_key affinity_module1 \
  --assay_context \
  --assay_context_dim 4096 \
  --assay_embedding_model qwen3 \
  --null_context_assays "" \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --split_method "pmid-level-random" \
  --device 0 \
  --max_epochs 100 \
  --patience 20 \
  > itc_context_aware_g_c_n10.log 2>&1 &
```

### Structural baseline: `f(g)`

This configuration predicts affinity from `g` without assay context:

```bash
nohup python scripts/train/train_AffinityGHead.py \
  --df_path bindingdb/itc/BindingDB_itc.tsv \
  --target_dir bindingdb/itc/boltz_results_yaml_affinity_input \
  --assay_type itc \
  --g_module_key affinity_module1 \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --split_method "pmid-level-random" \
  --device 0 \
  --max_epochs 100 \
  --patience 20 \
  > itc_baseline_g_n10.log 2>&1 &
```

### Context-only ablation: `f(c)`

This configuration removes `g` and predicts affinity from assay context alone:

```bash
nohup python scripts/train/train_AffinityGHead.py \
  --df_path bindingdb/itc/BindingDB_itc.tsv \
  --target_dir bindingdb/itc/boltz_results_yaml_affinity_input \
  --assay_type itc \
  --g_module_key affinity_module1 \
  --assay_context \
  --no_g \
  --assay_context_dim 4096 \
  --assay_embedding_model qwen3 \
  --null_context_assays "" \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --split_method "pmid-level-random" \
  --device 0 \
  --max_epochs 100 \
  --patience 20 \
  > itc_context_only_c_n10.log 2>&1 &
```
