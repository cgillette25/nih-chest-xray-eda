# CS542 Assignment 1: NIH Chest X-Ray EDA

**Name:** Chaz Gillette
**Student ID:** 2403643
**Date:** 2/27/2026
**Group Collaborators:** Marissa Estramonte (2405291), Anna Harner (2397569)

---

## GitHub Repository

https://github.com/cgillette25/nih-chest-xray-eda

---

## Accessing the Data

The dataset used in this project is the NIH Chest X-ray dataset, publicly available on Kaggle:

https://www.kaggle.com/datasets/nih-chest-xrays/data/data

To use this dataset locally, download it from the link above and place the contents in a folder named `data/` in the root of the repository. The script expects the following files at minimum:

- `data/Data_Entry_2017.csv`
- `data/BBox_List_2017.csv`

To run the EDA script:

```bash
source venv/bin/activate
python eda.py
```

---

## Resources Used

- Rajpurkar, P., et al. (2017). CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. arXiv:1711.05225. https://arxiv.org/abs/1711.05225
- Domain expert interview with a practicing Physician Assistant (PA) conducted as part of the assignment requirements.
- Claude (Anthropic) was used for write-up section organization and EDA code debugging.

---

## Dataset Credit

Wang et al. (2017). ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks. CVPR 2017.
