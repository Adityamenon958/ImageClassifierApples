# predict.py
import os
import argparse
import numpy as np
import shutil
import pandas as pd
import time
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array


def prepare_image(path, target_size):
    img = load_img(path, target_size=target_size)
    arr = img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)


def main(args):
    model_path = os.path.join(args.model_dir, args.model_name)
    if not os.path.exists(model_path):
        raise SystemExit("Model not found at: " + model_path)
    model = load_model(model_path)
    print("Loaded model:", model_path)

    unlabeled_dir = os.path.join(args.dataset, 'unlabeled')
    if not os.path.isdir(unlabeled_dir):
        raise SystemExit("Unlabeled folder not found: " + unlabeled_dir)

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)
    good_out = os.path.join(out_dir, 'good')
    bad_out = os.path.join(out_dir, 'bad')
    os.makedirs(good_out, exist_ok=True)
    os.makedirs(bad_out, exist_ok=True)

    results = []
    files = [f for f in os.listdir(unlabeled_dir)
             if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    files.sort()

    for fname in files:
        path = os.path.join(unlabeled_dir, fname)
        x = prepare_image(path, (args.img_size, args.img_size))
        p = model.predict(x)[0][0]  # sigmoid output
        label = 'good' if p >= args.threshold else 'bad'
        prob = float(p)
        results.append({'filename': fname, 'score': prob, 'label': label})
        dest = good_out if label == 'good' else bad_out
        shutil.copy(path, os.path.join(dest, fname))
        print(f"{fname} -> {label} (score={prob:.4f})")

    # Save CSV file safely
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(out_dir, f'predictions_{timestamp}.csv')
    df = pd.DataFrame(results).sort_values('score', ascending=False)
    df.to_csv(csv_path, index=False)
    print("Saved predictions to", csv_path)

    # === Generate Excel report with well-aligned thumbnails ===
    try:
        from openpyxl import Workbook
        from openpyxl.drawing.image import Image as ExcelImage

        excel_path = os.path.join(out_dir, f'predictions_with_images_{timestamp}.xlsx')
        print("📊 Generating Excel report with properly aligned thumbnails...")

        wb = Workbook()
        ws = wb.active
        ws.title = "Predictions"
        ws.append(["Image", "Score", "Label"])

        # Set column widths and formatting
        ws.column_dimensions['A'].width = 18
        ws.column_dimensions['B'].width = 12
        ws.column_dimensions['C'].width = 12

        thumb_px = 100
        row_height_points = int(thumb_px / 1.3333)  # convert px → Excel points (~75)

        for idx, row in df.iterrows():
            img_path = os.path.join(unlabeled_dir, row['filename'])
            ws.append(["", row['score'], row['label']])
            excel_row = idx + 2  # account for header row

            # set each row’s height to fit image
            ws.row_dimensions[excel_row].height = row_height_points

            if os.path.exists(img_path):
                try:
                    img = ExcelImage(img_path)
                    img.width = thumb_px
                    img.height = thumb_px
                    ws.add_image(img, f"A{excel_row}")
                except Exception as ie:
                    print(f"⚠️ Failed to embed {img_path}: {ie}")
            else:
                ws.cell(row=excel_row, column=1, value=row['filename'])

        wb.save(excel_path)
        print(f"✅ Excel report created: {excel_path}")

    except Exception as e:
        print("⚠️ Could not generate Excel report:", e)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='dataset', help='dataset folder path')
    parser.add_argument('--model_dir', default='outputs', help='where model is saved')
    parser.add_argument('--model_name', default='model_best.h5', help='model file to load')
    parser.add_argument('--output_dir', default='outputs/predictions', help='where to put classified images and CSV')
    parser.add_argument('--img_size', type=int, default=128)
    parser.add_argument('--threshold', type=float, default=0.5, help='sigmoid threshold to decide good vs bad')
    args = parser.parse_args()
    main(args)
