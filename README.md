# RankCredit for Occluded Person Re-Identification

RankCredit uses a PersonViT-B/16 appearance encoder and learns how to weight gallery references during reranking. It combines neighborhood refinement with temporal evidence on Occluded-Duke and Market-1501, and with local stripe features on partial-to-whole benchmarks.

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

Run the Occluded-Duke experiment from public initialization. This runs 120 epochs, extracts features, fits the B5.2 voting head on training examples and evaluates the official query and gallery split.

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

For Occluded-REID, Partial-REID and Partial-iLIDS, first train on Market-1501 and generate its vote weights. Then evaluate the transfer split using those artifacts. Set `--dataset` to `occ_reid`, `partial_reid` or `partial_ilids`.

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py --dataset partial_reid --data-root data \
  --checkpoint runs/market/encoder/checkpoints/epoch120.pt \
  --fit-dir runs/market/p4 --out runs/partial_reid
```

## Ablation and robustness experiments

See [experiment commands](formal_experiments/README.md) for the Occluded-Duke ablation table, multiple training seeds, retrieval controls, sensitivity analysis, and occlusion robustness tests. Retraining with the default Occluded-Duke filename order can change the sampled batches. Use the original ordered roster when comparing against a specific run from the original ordering.

## Acknowledgements

The encoder and training framework build on [PersonViT](https://github.com/hustvl/PersonViT) and [TransReID](https://github.com/damo-cv/TransReID). See [third-party notices](docs/third-party.md) for the bundled license texts.
