# Dataset preparation

Obtain each benchmark through its publisher or data custodian and use its original partitions. Keep the image basenames and the directory layout intact. Sample counts below refer to the protocol after applying the loader's filters.

| Dataset | CLI name | Training images | Query images | Gallery images | Source |
| --- | --- | ---: | ---: | ---: | --- |
| Occluded-DukeMTMC | `occluded_duke` | 15,618 | 2,210 | 17,661 | [PGFA dataset preparation](https://github.com/lightas/Occluded-DukeMTMC-Dataset#dataset-preparation) |
| Market-1501 | `market` | 12,936 | 3,368 | 15,913 | [Market-1501 project](https://zheng-lab-anu.github.io/Project/project_reid.html) |
| MSMT17 V1 | `msmt17` | 32,621 | 11,659 | 82,161 | [MSMT17 access and agreement](https://www.pkuvmc.com/dataset/dataset.html) |
| Partial-DukeMTMC-reID | `pduke` | 12,927 | 2,163 | 9,053 | [P-DukeMTMC-reID release](https://github.com/tinajia2012/ICME2018_Occluded-Person-Reidentification_datasets#p-dukemtmc-reid-dataset) |
| Occluded-REID | `occ_reid` | — | 1,000 | 1,000 | [Occluded-REID release](https://github.com/tinajia2012/ICME2018_Occluded-Person-Reidentification_datasets) |
| Partial-REID | `partial_reid` | — | 300 | 300 | [iSEE dataset releases](https://isee-ai.cn/resource.html) |
| Partial-iLIDS | `partial_ilids` | — | 119 | 119 | [P-iLIDS benchmark protocol](https://openaccess.thecvf.com/content_iccv_2015/papers/Zheng_Partial_Person_Re-Identification_ICCV_2015_paper.pdf#page=6) |

## Layout

```text
data/
├── Occluded_Duke/
│   ├── bounding_box_train/
│   ├── query/
│   └── bounding_box_test/
├── Market-1501-v15.09.15/
│   ├── bounding_box_train/
│   ├── query/
│   └── bounding_box_test/
├── MSMT17_V1/
│   ├── train/
│   ├── test/
│   ├── list_train.txt
│   ├── list_val.txt
│   ├── list_query.txt
│   └── list_gallery.txt
├── Partial-DukeMTMC-reID/
│   ├── train/
│   │   ├── occluded_body_images/
│   │   └── whole_body_images/
│   └── test/
│       ├── occluded_body_images/
│       └── whole_body_images/
├── Occluded-REID/
│   ├── occluded_body_images/
│   └── whole_body_images/
├── Partial-REID/
│   ├── partial_body_images/
│   └── whole_body_images/
└── Partial-iLIDS/
    ├── Probe/
    └── Gallery/
```

The PGFA release provides the official Occluded-Duke filename lists and a conversion script for researchers with access to DukeMTMC-reID. Prepare the three split folders using that protocol. For Partial-DukeMTMC-reID, obtain the publisher's 24,143-image version and keep its identity subdirectories. Access to both Duke derivatives depends on the underlying dataset access arrangements. [Occluded-Duke conversion instructions](https://github.com/lightas/Occluded-DukeMTMC-Dataset#dataset-preparation) · [Partial-Duke publisher](https://github.com/tinajia2012/ICME2018_Occluded-Person-Reidentification_datasets#p-dukemtmc-reid-dataset)

For Market-1501, retain the camera, sequence, and frame fields in the original basenames. The evaluation uses the single-query cross-camera protocol and filters the junk identities from the gallery.

Request MSMT17 V1 through its publisher. The loader combines the publisher's train and validation lists for training, and uses the original query and gallery lists for testing. [MSMT17 publisher](https://www.pkuvmc.com/dataset/dataset.html)

Occluded-REID, Partial-REID and Partial-iLIDS use the Market-1501 encoder and fitted vote weights. The Partial-REID archive may unpack as `Partial-REID_Dataset/`. For Partial-iLIDS, use the 119 partial probes and 119 corresponding whole-body gallery crops. Preserve the original numeric identity prefix on each crop.

## Validate a local split

```bash
python p4_data.py --dataset occluded_duke --data-root data \
  --output runs/occluded_duke_manifest.json
```

The manifest is generated from your local copy. The Occluded-Duke loader checks the set of filenames for each official split. Its default uses basename order and assigns contiguous training labels by numeric identity. A locally supplied `data/Occluded_Duke/roster.json` restores the original training labels and image order after the loader checks its checksum. Its `train`, `query` and `gallery` entries consist of rows with a basename, identity, zero-based camera and view. Use the original ordered roster if you have authorized access to it and need to reproduce checkpoint sampling or compare complete ranking arrays. A different image order can change identity sampling during training and the order of tied gallery items.
