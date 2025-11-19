# Models Directory

This folder contains all trained models organized by type.

## 📁 Structure

### `keras/` - Keras/TensorFlow Models (.h5)
Contains 8 classification models:
- `model_best.h5` - Best model from quick training
- `model_final.h5` - Final model from quick training
- `model_tl_best.h5` - Transfer learning best model
- `model_tl_final.h5` - Transfer learning final model
- `model_tl_finetuned_best.h5` - Finetuned best model
- `model_tl_finetuned_final.h5` - Finetuned final model
- `model_tl_finetuned_best_v1.h5` - Finetuned best v1 (backup)
- `model_tl_finetuned_final_v1.h5` - Finetuned final v1 (backup)

### `yolo/` - YOLO Base Models (.pt)
Contains 3 pre-trained YOLO models:
- `yolo11n.pt` - YOLO11 Nano
- `yolo11s.pt` - YOLO11 Small
- `yolov8n.pt` - YOLOv8 Nano

### `yolo_training/` - YOLO Training Checkpoints
Contains training checkpoints from various experiments, organized by experiment name:
- Each experiment folder contains:
  - `best.pt` - Best checkpoint during training
  - `last.pt` - Last checkpoint from training

**Experiments:**
- `apple_defect_final`
- `apple_defect_safe`
- `apple_defect_safe2`
- `apple_defect_yolov8n`
- `apple_finetune_stable`
- `apple_test_safe`
- `apple_yolo11s_finetune`
- `apple_yolo11s_finetune_aug_freeze10`
- `aug_standard`
- `aug_standard2`

## 📊 Summary
- **Total files:** 31 model files
- **Total size:** ~479 MB
- **Original locations preserved:** All models were copied (not moved) from their original locations

