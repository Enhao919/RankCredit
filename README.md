# RankCredit

Implementation of *Context-Conditioned Credit Assignment for Occluded Person Re-Identification*.

## Framework

RankCredit reranks PersonViT-B/16 retrieval results in three steps. Additive Score Decomposition (ASD) separates the base similarity from support contributed by gallery neighbors. Ranking Context Refinement (RCR) uses camera and timing metadata when available, and local stripe features for partial-to-whole matching. Marginal Credit Learning (MCL) learns a separate weight for each reference-to-candidate edge using the change in ranking utility when that edge is removed.

![RankCredit framework showing the PersonViT backbone, ASD, RCR, MCL, and the two training stages](docs/figures/framework.png)

## Main results

Rank-1 and mAP are reported as percentages on the official query and gallery splits. Occluded-REID uses the encoder and voting head trained on Market-1501, with no target-set refitting.

| Dataset | PersonViT-B/16 Rank-1 | PersonViT-B/16 mAP | RankCredit Rank-1 | RankCredit mAP |
| --- | ---: | ---: | ---: | ---: |
| Occluded-Duke | 79.91 | 72.63 | **92.08** | **84.82** |
| Occluded-REID | 94.30 | 92.73 | **94.70** | **94.58** |
| Partial-DukeMTMC-reID | 94.08 | 87.08 | **94.27** | **90.81** |
| Market-1501 | 97.06 | 94.11 | **97.71** | **95.12** |
| MSMT17 | 90.76 | 79.74 | **93.12** | **83.06** |

## Environment

The training configuration uses Linux x86-64, Python 3.10, PyTorch 2.7.1, torchvision 0.22.1 and two CUDA GPUs. The reference experiments used two RTX 3090 cards with CUDA 12.8 PyTorch wheels.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

For CPU evaluation, install the same PyTorch and torchvision versions from `https://download.pytorch.org/whl/cpu` and pass `--device cpu --extract-batch 64 --query-batch 96` to `evaluate.py`.

## Data and initialization

Prepare the official splits under `data/`, or pass their parent folder with `--data-root`. The layout, publisher links, and Occluded-Duke ordering options are documented in [Dataset preparation](docs/datasets.md).

For training, download the 256 × 128 PersonViT-B/16 LUPerson initialization to `weights/checkpoint0260.pth`, or pass its location with `--pretrained`. The training loader checks the checkpoint SHA-256. [PersonViT initialization](https://huggingface.co/lakeAGI/PersonViT/resolve/db5f050e08e827aac0227394a317b6bd7175a471/vitb.lup.256x128.wopt.csk.4-8.ar.375.n8/checkpoint0260.pth)

```text
6aea7dfd0f930a42e400ce7b1ee0fe57f2f2bec9acdc38c61675827a7f193d16
```

## Train and evaluate

Run the Occluded-Duke experiment from public initialization. This fine-tunes the encoder for 120 epochs, extracts features, fits the MCL voting head on the training set and evaluates the official query and gallery splits.

```bash
python reproduce.py --dataset occluded_duke --data-root data \
  --pretrained weights/checkpoint0260.pth --gpus 0,1 --seed 1234 \
  --out runs/occluded_duke
```

Use `market`, `msmt17`, or `pduke` with the same entry point for single-benchmark training and evaluation. The encoder is fine-tuned end to end with identity classification and triplet losses at 256 × 128 resolution. The reference global training batch is 64 for Occluded-Duke and 768 for the other training datasets, with four images per identity. Keep the batch and split fixed when comparing runs. The training script saves the resolved configuration and seed in `encoder/recipe.json`.

| Output | Location relative to the run directory |
| --- | --- |
| Encoder checkpoint | `encoder/checkpoints/epoch120.pt` |
| Vote weights and training information | `p4/strict_vote.pt`, `p4/strict_fit.json` |
| Temporal prior for Occluded-Duke and Market-1501 | `p4/frame_prior.pt` |
| Rank-1, Rank-5, Rank-10 and mAP | `p4/metrics.json` |
| Query metrics and gallery ranks | `p4/per_query.npz`, `p4/gallery_rankings.npy` |

The scores in `metrics.json` are fractions between 0 and 1.

To run only encoder training, launch `train.py` with two processes.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 train.py \
  --dataset occluded_duke --data-root data --pretrained weights/checkpoint0260.pth \
  --seed 1234 --out runs/occluded_duke/encoder
```

## Evaluate a trained run

Use the encoder and fitted vote weights from the same run. The fit directory also supplies the temporal prior for Occluded-Duke and Market-1501.

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset occluded_duke \
  --data-root data --checkpoint runs/occluded_duke/encoder/checkpoints/epoch120.pt \
  --fit-dir runs/occluded_duke/p4 --out runs/occluded_duke_eval
```

If an encoder is available and the fitting stage still needs to run, use `python p4.py run` with the dataset, data root, encoder checkpoint and work directory. Adjust `--extract-batch` and `--query-batch` for evaluation memory, and keep settings fixed across methods in a comparison.

For the Occluded-REID transfer experiment, first run `reproduce.py` with `--dataset market --out runs/market`. Then evaluate the transfer split with the resulting encoder and fitted head.

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset occ_reid --data-root data \
  --checkpoint runs/market/encoder/checkpoints/epoch120.pt \
  --fit-dir runs/market/p4 --out runs/occ_reid
```

Retraining with the default Occluded-Duke filename order can change the sampled batches. See [Dataset preparation](docs/datasets.md) for the optional step to match the original image order.

## Acknowledgements

The encoder and training framework build on [PersonViT](https://github.com/hustvl/PersonViT) and [TransReID](https://github.com/damo-cv/TransReID). See [third-party notices](docs/third-party.md) for the bundled license texts.
