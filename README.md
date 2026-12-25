# INTraJ

This repository contains the currently released **Resonance + INTraJ** implementation.

[Source code](https://github.com/11isnotavailable/INTraJ) · [ETH-UCY checkpoints on Hugging Face](https://huggingface.co/FhwuTrqr/INTraJ/tree/main/weights)

At this stage, we only open-source the **Resonance backbone integration** of INTraJ.

The other paradigms mentioned in the paper are **coming soon**:

- `QCNet + INTraJ`
- `DeMo + INTraJ`

## Results from the paper

| Method (ADE/FDE ↓) | ETH | Hotel | Univ | Zara1 | Zara2 | Average | SDD |
|---|---|---|---|---|---|---|---|
| Resonance (2025) | 0.23 / 0.35 | 0.10 / 0.15 | 0.24 / 0.41 | 0.17 / 0.29 | 0.13 / 0.22 | 0.17 / 0.28 | 6.27 / 10.02 |
| **Ours (Resonance)** | **0.23 / 0.35** | **0.10 / 0.15** | **0.23 / 0.34** | **0.17 / 0.29** | 0.14 / **0.21** | **0.17 / 0.26** | **6.19 / 9.87** |

## What Is Included

- runnable `main.py`
- `resonance/` with the two-stage INTraJ plugin
- `qpid/` runtime framework
- `dataset_configs/`
- `scripts/train_ethucy_plugin.sh` for ETH-UCY split training

## Core Idea

This released version instantiates INTraJ on top of the Resonance backbone through a two-stage plugin:

1. build a planning-oriented reference trajectory
2. recover a reactive residual from the gap between the full prediction and the planning reference
3. use a gate to selectively inject the reactive correction

In code, the main switch is:

```bash
--use_two_stage_plugin 1
```

## Environment

Python `3.10` is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

This repository does not include raw datasets.

You should prepare datasets using the same processed data format expected by the included `qpid` framework and `dataset_configs`.

## Training

Run commands from the repository root.

### SDD

```bash
python main.py \
  --model re \
  --split sdd \
  --model_name re_sdd_intraj_plugin \
  --restore_args ./weights/resdd \
  --restore ./weights/resdd \
  --load_part 1 \
  --use_two_stage_plugin 1 \
  --freeze_backbone 1 \
  --plugin_detach_backbone 1
```

### NBA

```bash
python main.py \
  --model re \
  --split nba50k \
  --model_name re_nba50k_intraj_plugin \
  --restore_args ./weights/renba50k \
  --restore ./weights/renba50k \
  --load_part 1 \
  --use_two_stage_plugin 1 \
  --freeze_backbone 1 \
  --plugin_detach_backbone 1
```

### ETH-UCY

You can either run split-specific commands manually, or use:

```bash
bash scripts/train_ethucy_plugin.sh
```

Manual example for `eth`:

```bash
python main.py \
  --model re \
  --split eth \
  --model_name re_eth_intraj_plugin \
  --restore_args ./weights/reeth \
  --restore ./weights/reeth \
  --load_part 1 \
  --use_two_stage_plugin 1 \
  --freeze_backbone 1 \
  --plugin_detach_backbone 1
```

The same pattern applies to:

- `hotel`
- `univ13`
- `zara1`
- `zara2`

## Testing

Test a saved experiment:

```bash
python main.py --load ./logs/YOUR_EXPERIMENT_DIR
```

If you want best-of-20 evaluation at test time:

```bash
python main.py \
  --load ./logs/YOUR_EXPERIMENT_DIR \
  --K 20
```

## Notes

- This release currently focuses on the **Resonance + INTraJ** branch only.
- `QCNet + INTraJ` and `DeMo + INTraJ` are not included in this repository yet.
- For the broader Resonance upstream context, see the original upstream project separately.
