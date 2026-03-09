import cv2
import numpy as np
import os
import glob
from ultralytics import YOLO


def batch_process_hybrid_masks():
    # ==========================================
    # 1. Paths Setup
    # ==========================================
    model_path = r"C:\Users\moti\Desktop\Phyton projects\imageproccesing\FINAL PROJECT\Pictures\runs\segment\train3\weights\best.pt"
    # התיקייה שסורקים - שנה ל-'easy' או 'hard' לפי הצורך
    input_dir = r"C:\Users\moti\Desktop\Phyton projects\imageproccesing\FINAL PROJECT\Pictures\Hard_Cropped_PNG"
    # תיקיית תוצאות
    output_dir = r"C:\Users\moti\PycharmProjects\DendritesCV\dendrites_cv\hybrid_results"

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print("Loading YOLO model...")
    model = YOLO(model_path)

    # איסוף כל התמונות בתיקייה
    image_files = glob.glob(os.path.join(input_dir, "*.tif")) + \
                  glob.glob(os.path.join(input_dir, "*.jpg")) + \
                  glob.glob(os.path.join(input_dir, "*.png"))

    print(f"Found {len(image_files)} images. Starting batch processing...")

    for img_path in image_files:
        filename = os.path.basename(img_path)
        print(f"Processing: {filename}")

        # --- לוגיקת הסקריפט המקורי שלך ---

        # Run YOLO to find the general area
        results = model.predict(source=img_path, conf=0.5, save=False, retina_masks=True, verbose=False)

        original_img = cv2.imread(img_path, 0)
        if original_img is None: continue
        original_height, original_width = original_img.shape[:2]

        if results[0].masks is None:
            # אם לא נמצאו דנדריטים, ניצור מסיכה שחורה ריקה
            final_binary_mask = np.zeros((original_height, original_width), dtype=np.uint8)
        else:
            # Flatten YOLO masks
            masks_data = results[0].masks.data.cpu().numpy()
            combined_yolo_mask = np.any(masks_data, axis=0).astype(np.uint8)
            yolo_mask = cv2.resize(combined_yolo_mask, (original_width, original_height),
                                   interpolation=cv2.INTER_NEAREST)
            yolo_mask = yolo_mask * 255

            # Safe envelope
            safe_yolo_envelope = cv2.dilate(yolo_mask, np.ones((15, 15), np.uint8), iterations=1)

            # Classic CV: Otsu inside envelope
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced_img = clahe.apply(original_img)
            pixels_in_roi = enhanced_img[safe_yolo_envelope == 255]

            if len(pixels_in_roi) > 0:
                otsu_val, _ = cv2.threshold(pixels_in_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                _, binary_mask = cv2.threshold(enhanced_img, otsu_val, 255, cv2.THRESH_BINARY)
                filtered_dendrites = cv2.bitwise_and(binary_mask, safe_yolo_envelope)

                # Severing the Anode Base
                horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (80, 2))
                anode_base_line = cv2.morphologyEx(filtered_dendrites, cv2.MORPH_OPEN, horizontal_kernel)
                anode_base_line = cv2.dilate(anode_base_line, np.ones((4, 1), np.uint8), iterations=1)
                forest_mask = cv2.subtract(filtered_dendrites, anode_base_line)

                # Morphology: Prevent "Hand-Holding"
                kernel_connect = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5))
                connected_mask = cv2.morphologyEx(forest_mask, cv2.MORPH_CLOSE, kernel_connect)
                kernel_cut = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                separated_mask = cv2.morphologyEx(connected_mask, cv2.MORPH_OPEN, kernel_cut)

                # Filter dots
                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(separated_mask, connectivity=8)
                final_binary_mask = np.zeros_like(separated_mask)
                for i in range(1, num_labels):
                    if stats[i, cv2.CC_STAT_AREA] >= 30:
                        final_binary_mask[labels == i] = 255
            else:
                final_binary_mask = np.zeros((original_height, original_width), dtype=np.uint8)

        # שמירת התוצאה
        output_filename = f"hybrid_mask_{filename}.png"
        cv2.imwrite(os.path.join(output_dir, output_filename), final_binary_mask)

    print(f"\nDone! Masks saved to {output_dir}")


if __name__ == '__main__':
    batch_process_hybrid_masks()