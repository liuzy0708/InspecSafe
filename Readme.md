# InspecSafe-V1

[![Scientific Data](https://img.shields.io/badge/Scientific%20Data-2026-0078A3)](https://www.nature.com/articles/s41597-026-07796-x)
[![Dataset on Hugging Face](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/Tetrabot2026/InspecSafe-V1)
[![Zenodo archive](https://img.shields.io/badge/Zenodo-v1.0.1-1682D4)](https://doi.org/10.5281/zenodo.19885643)
[![Dataset license](https://img.shields.io/badge/Data%20license-CC%20BY%204.0-lightgrey)](#dataset-license)
[![Cite](https://img.shields.io/badge/Cite-BibTeX-blue)](#citation)

**[Multimodal Benchmark for Safety Assessment in Industrial Inspection Scenarios](https://www.nature.com/articles/s41597-026-07796-x)**<br>
Zeyi Liu, Shuang Liu, Jihai Min, Zhaoheng Zhang, Jun Cen, Pengyu Han, Songqiao Hu, Zihan Meng, Xiao He, and Donghua Zhou<br>
*Scientific Data* **13**, 1198 (2026) · Accepted 29 June 2026 · Published 17 August 2026

[DOI 10.1038/s41597-026-07796-x](https://doi.org/10.1038/s41597-026-07796-x) · [Journal PDF](https://www.nature.com/articles/s41597-026-07796-x.pdf) · [Accepted manuscript on arXiv](https://arxiv.org/abs/2601.21173v2)

InspecSafe-V1 tests whether vision–language models can describe an industrial inspection image and assign the correct safety level. The setting matters. For example, the benchmark labels a worker without a hard hat as Level I in a petrochemical plant and Level II in a tunnel.

The dataset contains **5,013 inspection instances** collected by **41 robots** at **2,239 inspection points**. Each instance pairs an RGB keyframe with object polygons, a scene description, and a safety label. The polygons cover **234 object categories** across the dataset.

<p align="center">
  <img width="886" alt="Overview of the five inspection settings, robot platforms, sensor streams, and annotations in InspecSafe-V1" src="https://github.com/user-attachments/assets/fe60deb8-da6a-4a97-9e1d-21fbc2d31ba5" />
</p>

## Data Access

Download `train.tar.gz` and `test.tar.gz` from [Hugging Face](https://huggingface.co/datasets/Tetrabot2026/InspecSafe-V1/tree/main). The paper cites the [Zenodo archive of version 1.0.1](https://doi.org/10.5281/zenodo.19885643).

| Split | Normal (Level IV) | Abnormal (Levels I–III) | Total |
| --- | ---: | ---: | ---: |
| Train | 3,014 | 749 | 3,763 |
| Test | 999 | 251 | 1,250 |
| **Total** | **4,013** | **1,000** | **5,013** |

The authors sampled frames at fixed intervals within each inspection point to reduce overlap between adjacent frames. If you need a validation set, set aside part of the training split.

## Dataset Organization

An **inspection point** is a location on a robot's route. An **inspection instance** is one annotated frame from that location. A point can have several instances, distinguished by filename suffixes such as `-001` and `-002`.

Both `train/` and `test/` follow the same layout.

```text
train/
├── Annotations/
│   ├── Normal_data/<point_id>/
│   └── Anomaly_data/<point_id>/
├── Other_modalities/<point_id>/
└── Parameters/
```

- In `Annotations/`, files with the same stem contain the RGB frame (`.jpg`), LabelMe-style polygons (`.json`), and scene description with its safety level (`.txt`).
- Use the same `<point_id>` in `Other_modalities/` to find the corresponding recordings. Use timestamps to align the streams.
- `Parameters/` contains device settings and calibration files.

[`dataset_loader.py`](dataset_loader.py) shows how to load the annotated frames. For optional recordings, check the filename patterns in `_scan_multimodal_data`. The release uses suffixes such as `-visible.mp4`, while the example loader looks for `_visible_`.

## Covered Scenarios

The robots inspected tunnels, power facilities, sintering equipment, oil and gas plants, and coal conveyor trestles.

<p align="center">
  <img width="890" alt="Example inspection routes, sampling points, and images captured along each route" src="https://github.com/user-attachments/assets/3622f4d4-00e0-410f-94e9-aa347143aaf8" />
</p>

### Robot Platforms and Sensors

Wheeled and rail-mounted robots recorded RGB video. Seven additional modalities are available across the dataset, depending on the robot and inspection point. The paper lists depth cameras and LiDAR as the point-cloud sensors in Table 2.

<p align="center">
  <img width="911" alt="Sensor positions on wheeled and suspended-rail inspection robots" src="https://github.com/user-attachments/assets/750ad1e7-cf7a-40f7-b2df-aec8b8f5e816" />
</p>

| Recording | File format | Typical capture |
| --- | --- | --- |
| RGB and infrared video | MP4 (`.mp4`) | 10–15 seconds per clip |
| Audio | WAV (`.wav`) | 10–15 seconds, stereo, 8 kHz |
| Depth and radar point clouds | ROS bag (`.bag`) | 3 seconds at 15 Hz |
| Gas concentration, temperature, and humidity | JSON in `-sensor.txt` | Timestamped sensor readings |

## Annotations and Safety Levels

Annotators traced object boundaries as polygons and described the visible objects, events, and hazards in each frame. When several hazards appear together, the most severe one determines the frame's label.

| Level | Meaning |
| --- | --- |
| I | Highest risk |
| II | Intermediate risk |
| III | Lower risk |
| IV | No hazard observed |

[Table 3 in the paper](https://www.nature.com/articles/s41597-026-07796-x#Tab3) lists the criteria for each scenario. Reviewers checked the annotations in two independent rounds, sampling 5% of the visual annotations per round and 10% of the semantic annotations for review.

<p align="center">
  <img width="876" alt="Frame selection, sensor alignment, polygon annotation, semantic review, and data packaging" src="https://github.com/user-attachments/assets/5cf2efa2-9be6-4f3b-8e87-ae090828b030" />
</p>

## Benchmark

The published benchmark uses one RGB keyframe and the prompt in Supplementary Section S2. It evaluates two outputs on the **1,250 test frames**.

| Output | Metric |
| --- | --- |
| Predicted safety level | Accuracy, the fraction of predictions that match the annotated level |
| Generated scene description | Mean cosine similarity between BGE-M3 embeddings of generated and reference descriptions |

[Figure 6](https://www.nature.com/articles/s41597-026-07796-x#Fig6) reports the model results. Supplementary Section S3 contains the confusion matrices.

### Evaluation Scripts

| Script | Purpose |
| --- | --- |
| [`model_api_generate_results.py`](model_api_generate_results.py) | Send keyframes and the prompt to a model API and save its responses. |
| [`model_benchmark_evaluation.py`](model_benchmark_evaluation.py) | Compare generated and reference texts using BGE-M3 through Ollama. |
| [`model_confusion_matrix.py`](model_confusion_matrix.py) | Plot predicted safety levels against the reference labels. |

Configure the API endpoint, credentials, and test image path before generating predictions. In both evaluation scripts, point `MODEL_RESULTS_PATH` to the directory where the generation script writes its `.txt` files (`OUTPUT_DIR`).

### Class Imbalance

The proportion of abnormal instances varies by scenario, from 0.1% in metallurgy to 34.9% in oil and gas. When comparing models, check per-scenario results and false positives alongside overall accuracy.

<p align="center">
  <img width="900" alt="Normal and abnormal samples by scenario, the ten most frequent object categories, and inspection points by robot model" src="https://github.com/user-attachments/assets/e7f41180-edd3-4543-bbf2-8198bff0e731" />
</p>

The annotations and aligned recordings also support instance segmentation, multimodal fusion, recognition of rare objects, and evaluation across industrial settings.

## Dataset License

The [InspecSafe-V1 dataset](https://huggingface.co/datasets/Tetrabot2026/InspecSafe-V1#license) is released under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The authors anonymized or removed privacy- and safety-sensitive content before release.

## Citation

If you use InspecSafe-V1, please cite the [Scientific Data article](https://doi.org/10.1038/s41597-026-07796-x) and the [archived dataset](https://doi.org/10.5281/zenodo.19885643).

```bibtex
@article{InspecSafe-V1,
  author  = {Liu, Zeyi and Liu, Shuang and Min, Jihai and Zhang, Zhaoheng and
             Cen, Jun and Han, Pengyu and Hu, Songqiao and Meng, Zihan and
             He, Xiao and Zhou, Donghua},
  title   = {Multimodal Benchmark for Safety Assessment in Industrial Inspection Scenarios},
  journal = {Scientific Data},
  year    = {2026},
  volume  = {13},
  number  = {1},
  pages   = {1198},
  doi     = {10.1038/s41597-026-07796-x},
  url     = {https://doi.org/10.1038/s41597-026-07796-x}
}
```

```bibtex
@misc{InspecSafe-V1-data,
  author       = {Liu, Zeyi and Liu, Shuang and Min, Jihai and Zhang, Zhaoheng and
                  Cen, Jun and Han, Pengyu and Hu, Songqiao and Meng, Zihan and
                  He, Xiao and Zhou, Donghua},
  title        = {Multimodal Benchmark for Safety Assessment in Industrial Inspection Scenarios},
  year         = {2026},
  howpublished = {Zenodo},
  note         = {Data set, version 1.0.1},
  doi          = {10.5281/zenodo.19885643},
  url          = {https://doi.org/10.5281/zenodo.19885643}
}
```

## Contact

For questions or bug reports, [open an issue](https://github.com/liuzy0708/InspecSafe/issues). For data issues, include the inspection point and instance IDs, relevant timestamps, file paths, and steps to reproduce the problem.

## Acknowledgements

InspecSafe-V1 is a collaboration between Tsinghua University, TetraBOT Intelligence Co., Ltd., DAMO Academy at Alibaba Group, and Southeast University.
