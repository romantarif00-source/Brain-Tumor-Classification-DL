# Brain Tumor Classification — CS455L

TensorFlow/Keras project for classifying the Jun Cheng brain MRI dataset into Meningioma, Glioma and Pituitary classes. It compares an ANN baseline, a custom CNN and MobileNetV2 transfer learning, and includes a Streamlit prediction dashboard.

## Dataset and licence
- Source: Jun Cheng, *brain tumor dataset*, Figshare.
- DOI: https://doi.org/10.6084/m9.figshare.1512427
- 3,064 contrast-enhanced T1-weighted MRI slices from 233 patients.
- Licence: CC BY 4.0. Verify the current Figshare record and cite it when redistributing/reporting.
- MATLAB `.mat` files contain `cjdata.image`, `cjdata.label` and `cjdata.PID`.
- Original labels: 1 = Meningioma, 2 = Glioma, 3 = Pituitary.

## Setup
Use Python 3.10–3.12 in a virtual environment.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Download and train
```bash
python download_dataset.py
python train.py
```
The downloader retrieves files listed by the Figshare article API and extracts ZIP files into `data/raw`. The first MobileNetV2 run may download ImageNet pretrained weights, so internet access is required.

Training writes `.keras` models to `artifacts/models/` and metrics, learning curves, confusion matrices, classification reports and actual misclassified test examples to `artifacts/results/`.

The split groups images by patient ID to reduce patient overlap. The 70/15/15 split is a target; exact proportions can vary because whole patients are assigned together. Inspect printed class counts and split metadata.

## Run GUI
After training:
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit, usually http://localhost:8501.

## Limitations
This is an educational three-class classifier, not a healthy-vs-tumor detector. It cannot reliably classify healthy MRI scans or classes outside the training labels. Predictions are not clinical diagnoses. Report only measured test results; do not invent accuracy or failure cases. Team members should test, modify, document and understand their own implementation.

## Suggested repository layout
```text
BrainTumor_DL_Project/
├── app.py
├── train.py
├── download_dataset.py
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_utils.py
│   └── models.py
├── data/raw/
└── artifacts/models/ and artifacts/results/
```

## Citation
Cheng, J. et al. (2015). Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition. *PLOS ONE*, 10(10), e0140381. https://doi.org/10.1371/journal.pone.0140381

Cheng, J. (2017). *brain tumor dataset*. Figshare. https://doi.org/10.6084/m9.figshare.1512427
