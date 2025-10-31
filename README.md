# 🍎 Apple Quality Classifier (Good vs Bad)

This project uses **TensorFlow + Keras transfer learning** to classify apple images as `good` or `bad`.  
It fine-tunes a pre-trained CNN model and generates structured predictions with image previews in Excel.

## 🧩 Features
- Transfer learning-based training (`training_tl.py`, `finetune_tl.py`)
- Evaluation and confusion matrix (`evaluate_val.py`)
- Predict script with auto folder classification & Excel reports (`predict.py`)
- Supports reproducible experiments with configurable arguments

## 🚀 Quick Start
```bash
git clone https://github.com/<your-username>/apple-classifier.git
cd apple-classifier
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## 📁 Project Structure
```
ImageClassifierApples/
├── training_tl.py          # Transfer learning training script
├── finetune_tl.py          # Fine-tuning script
├── predict.py              # Prediction and classification script
├── evaluate_val.py         # Model evaluation script
├── count_classes.py        # Dataset statistics
├── create_subset.py        # Create dataset subsets
├── requirements.txt        # Python dependencies
└── dataset/                # Training data (not included in repo)
    ├── train/
    │   ├── good/           # Good apple images
    │   └── bad/            # Bad apple images
    └── unlabeled/          # Images to classify
```

## 📋 Requirements
- Python 3.8+
- TensorFlow 2.11+
- See `requirements.txt` for full dependencies

## 🔧 Usage

### Training
```bash
python training_tl.py
```

### Fine-tuning
```bash
python finetune_tl.py
```

### Making Predictions
```bash
python predict.py --dataset dataset --model_dir outputs_tl --model_name model_tl_finetuned_final.h5 --output_dir predictions
```

## 📊 Output
The prediction script generates:
- CSV file with predictions and scores
- Excel file with image thumbnails and classifications
- Organized folders (`good/` and `bad/`) with classified images

