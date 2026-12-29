# RankCredit experiments on Occluded-Duke

Run these commands from the repository root after preparing the environment, dataset, and PersonViT initialization described in the [main README](../README.md). Set `CUDA_VISIBLE_DEVICES` to two suitable GPUs for training. The feature extraction and replay commands accept `--device cpu` and an adjustable `--batch`.

## Main ablation

Generate the O04 encoder and the strict B5.2 fit using the main pipeline. Train a second PersonViT encoder with the original augmentation for D00.

```bash
DATA=data
INIT=weights/checkpoint0260.pth
RUN=runs/formal
F=formal_experiments

python reproduce.py --dataset occluded_duke --data-root "$DATA" \
  --pretrained "$INIT" --gpus 0,1 --out runs/occluded_duke
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  code/training/train_p4.py --dataset occluded_duke --augmentation original \
  --seed 1234 --data-root "$DATA" --pretrained "$INIT" --out "$RUN/original"

O04=runs/occluded_duke/encoder/checkpoints/epoch120.pt
FIT=runs/occluded_duke/p4
ORG=$RUN/original/checkpoints/epoch120.pt

python "$F/run.py" extract --checkpoint "$O04" --data-root "$DATA" \
  --parts --device cuda:0 --batch 128 --out "$RUN/o04.pt"
python "$F/run.py" extract --checkpoint "$ORG" --data-root "$DATA" \
  --no-parts --device cuda:0 --batch 128 --out "$RUN/original.pt"
python "$F/run.py" replay --bank "$RUN/o04.pt" --original-bank "$RUN/original.pt" \
  --fit-dir "$FIT" --methods D00 F11000 F11100 F11010 F11110 --out "$RUN/main_ablation"
```

| Method | Encoder | A4 | Temporal and candidate evidence | Voting |
| --- | --- | --- | --- | --- |
| D00 | PersonViT | Off | Off | CLS retrieval |
| F11000 | O04 | On | Off | Uniform |
| F11100 | O04 | On | On | Uniform |
| F11010 | O04 | On | Off | Strict B5.2 |
| F11110 | O04 | On | On | Strict B5.2 |

The replay reports Rank-1, Rank-5, Rank-10, and mAP in `metrics.json`. Pass `--save-rankings` to retain full-gallery rankings.

## Retrieval and vote-loss controls

```bash
python "$F/run.py" replay --bank "$RUN/o04.pt" --fit-dir "$FIT" \
  --methods aqe weighted_aqe ordinary_knn retain_return legal_mean time_direct time_bridge \
  time_joint_no_admission visual_only similarity candidate_specific reference_shared \
  rank_weight_halved F11110 rank_weight_doubled --out "$RUN/retrieval_controls"

python "$F/run.py" fit-votes --bank "$FIT/train_bank.pt" --device cuda:0 \
  --batch 96 --seed 1234 --out "$RUN/vote_refits"
python "$F/run.py" replay --bank "$RUN/o04.pt" --fit-dir "$FIT" \
  --refits "$RUN/vote_refits" --methods b5 b51 rank_only ap_only no_order_loss \
  --out "$RUN/vote_controls"
```

Each learned vote control uses the same training identities and four training views for 300 optimizer updates. For seed comparisons, repeat the main pipeline and the D00 training command with seeds 1234, 1235, and 1236. Use a separate output directory per seed and pass each O04 run's own strict fit to the corresponding replay. The trainer's `--augmentation` and `--loss` options also expose the individual backbone controls. Use `--methods CLS` to evaluate a backbone directly.

## Identity-disjoint sensitivity

Supply the Occluded-Duke holdout partition as a local JSON file with `fit`, `development`, and `confirmation` keys. Each group requires `identities`, `queries`, and `gallery` arrays. The image entries are basenames relative to `bounding_box_train/`, and the three identity groups must be disjoint. The repository's [training protocol](configs/held_protocol.json) records the counts and the fingerprint of the original partition. Use the matching split file to reproduce that partition.

```bash
SCOPE=/path/to/occluded_duke_held.json
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  "$F/train_held.py" --data-root "$DATA" --pretrained "$INIT" \
  --scope "$SCOPE" --out "$RUN/held_encoder"
python "$F/run.py" fit-held-prior --scope "$SCOPE" --out "$RUN/held_prior.pt"
python "$F/run.py" extract --scope "$SCOPE" --data-root "$DATA" \
  --checkpoint "$RUN/held_encoder/checkpoints/epoch120.pt" --parts \
  --device cuda:0 --batch 128 --out "$RUN/held.pt"
python "$F/run.py" replay --bank "$RUN/held.pt" --prior "$RUN/held_prior.pt" \
  --methods uniform similarity legal_mean m2_off time_direct time_bridge time_joint_no_admission \
  visual_only aqe weighted_aqe ordinary_knn retain_return restart_025 restart_075 \
  gain_050 gain_100 admission_2 c40 c70 r4 r12 --out "$RUN/held_sensitivity"
```

The held experiment uses 510 identities for training and 96 separate identities for the final held retrieval evaluation. Fit the timing prior using the training group before extracting held features. Two BF16-capable GPUs are required for the held encoder. To run the training in two stages, use `--through-epoch 30` and then `--through-epoch 120` with the same output directory.

## Occlusion robustness

Reuse the clean galleries from the main ablation. Extract masked queries for each of the three vertical positions and five heights.

```bash
for pos in upper middle lower; do
  for size in 10 20 30 40 50; do
    case_name="${pos}_${size}"
    python "$F/run.py" extract --checkpoint "$O04" --data-root "$DATA" \
      --mask "$case_name" --device cuda:0 --batch 128 --out "$RUN/masks_o04/$case_name.pt"
    python "$F/run.py" extract --checkpoint "$ORG" --data-root "$DATA" \
      --mask "$case_name" --device cuda:0 --batch 128 --out "$RUN/masks_original/$case_name.pt"
  done
done
python "$F/run.py" robustness --fit-dir "$FIT" --bank "$RUN/o04.pt" \
  --original-bank "$RUN/original.pt" --o04-masks "$RUN/masks_o04" \
  --original-masks "$RUN/masks_original" --out "$RUN/robustness"
```

## Efficiency and plots

```bash
python "$F/benchmark.py" paired --fit-dir "$FIT" --original-bank "$RUN/original.pt" \
  --o04-bank "$RUN/o04.pt" --device cuda:0 --query-batch 96 \
  --repeats 3 --out "$RUN/paired_timing"
python "$F/benchmark.py" end-to-end --fit-dir "$FIT" --checkpoint "$O04" \
  --data-root "$DATA" --device cuda:0 --extract-batch 128 --query-batch 96 --out "$RUN/end_to_end"
python "$F/figures.py" --held-json "$RUN/held_sensitivity/metrics.json" \
  --official-json "$RUN/retrieval_controls/metrics.json" \
  --robustness-json "$RUN/robustness/metrics.json" --out "$RUN/figures"
```

Report the device and batch settings with timing results. Paired timing warms up both approaches on one device and measures retrieval. End-to-end timing starts with JPEG decoding and finishes with rankings in memory. To use two GPUs for feature extraction, pass `--gpus 0,1` to the end-to-end command.
