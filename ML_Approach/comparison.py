import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
import os


def calculate_statistical_metrics(gt_bool, pred_bool):
    """
    Takes two boolean matrices (True/False) and calculates the probability of overlap.
    Returns the statistical metrics and a color-coded error map.
    """
    # ==========================================
    # 1. CONFUSION MATRIX CALCULATION
    # ==========================================
    # True Positive (TP): Both algorithms agree it is a dendrite (True AND True)
    intersection = np.logical_and(gt_bool, pred_bool)
    TP = np.sum(intersection)

    # False Positive (FP): Prediction is True, but Ground Truth is False (Algorithm hallucinated)
    FP = np.sum(np.logical_and(pred_bool, np.logical_not(gt_bool)))

    # False Negative (FN): Ground Truth is True, but Prediction is False (Algorithm missed it)
    FN = np.sum(np.logical_and(gt_bool, np.logical_not(pred_bool)))

    # ==========================================
    # 2. METRICS CALCULATION
    # ==========================================
    # Add a tiny number (1e-6) to prevent dividing by zero if the image is completely black.
    smooth = 1e-6

    # IoU = The probability that a predicted pixel perfectly matches a real pixel in the combined area.
    iou = TP / (TP + FP + FN + smooth)

    # Dice Score = Gives double weight to the successful matches (F1-Score equivalent).
    dice = (2.0 * TP) / (np.sum(gt_bool) + np.sum(pred_bool) + smooth)

    # Precision = Out of all pixels the algorithm claimed were dendrites, what percentage were real?
    precision = TP / (TP + FP + smooth)

    # Recall = Out of all real dendrite pixels, what percentage did the algorithm successfully find?
    recall = TP / (TP + FN + smooth)

    # ==========================================
    # 3. BUILD ERROR MAP (RGB)
    # ==========================================
    # Create a blank canvas with 3 color channels (Blue, Green, Red)
    h, w = gt_bool.shape
    error_map = np.zeros((h, w, 3), dtype=np.uint8)

    # Color the pixels based on statistical logic
    error_map[intersection] = [0, 255, 0]  # GREEN: Perfect Match (TP)
    error_map[np.logical_and(pred_bool, np.logical_not(gt_bool))] = [0, 0, 255]  # RED: Overdrawn / Noise (FP)
    error_map[np.logical_and(gt_bool, np.logical_not(pred_bool))] = [255, 0, 0]  # BLUE: Missed Data (FN)

    return iou, dice, precision, recall, error_map


def evaluate_master_pipeline(original_image_path, gt_mask_path, classic_mask_path, yolo_model_path):
    # ==========================================
    # 1. LOAD ORIGINAL IMAGE & GROUND TRUTH
    # ==========================================
    # Load the original SEM image and the manual Roboflow label
    original_img = cv2.imread(original_image_path, 0)
    gt_mask = cv2.imread(gt_mask_path, 0)

    # Safety check to ensure files were found
    if original_img is None or gt_mask is None:
        print("Error: Could not load the original image or Ground Truth mask.")
        return

    # Get the exact dimensions of the Ground Truth to align everything else
    target_shape = (gt_mask.shape[1], gt_mask.shape[0])  # (width, height)

    # ==========================================
    # 2. PREPARE CLASSIC MASK
    # ==========================================
    # Load the mask we generated previously using our classic CV script
    classic_mask = cv2.imread(classic_mask_path, 0)

    # Resize the classic mask to match the Ground Truth perfectly
    # INTER_NEAREST prevents blurry gray pixels during the resize
    classic_mask = cv2.resize(classic_mask, target_shape, interpolation=cv2.INTER_NEAREST)

    # ==========================================
    # 3. GENERATE YOLO MASK ON THE FLY
    # ==========================================
    print("Loading YOLO model and generating prediction...")
    model = YOLO(yolo_model_path)

    # Run prediction on the original image
    results = model.predict(source=original_image_path, conf=0.5, save=False, retina_masks=True)

    # Create a blank black mask just in case YOLO finds nothing
    yolo_mask = np.zeros((original_img.shape[0], original_img.shape[1]), dtype=np.uint8)

    if results[0].masks is not None:
        # Extract the GPU tensor data, move to CPU, and convert to numpy array
        masks_data = results[0].masks.data.cpu().numpy()

        # Combine all found objects into a single flat mask layer
        combined_yolo = np.any(masks_data, axis=0).astype(np.uint8) * 255

        # Resize YOLO output to match the original image size
        yolo_mask = cv2.resize(combined_yolo, (original_img.shape[1], original_img.shape[0]),
                               interpolation=cv2.INTER_NEAREST)

    # Resize the final YOLO mask to match the Ground Truth shape for fair comparison
    yolo_mask = cv2.resize(yolo_mask, target_shape, interpolation=cv2.INTER_NEAREST)

    # ==========================================
    # 4. CONVERT TO PURE LOGIC (BOOLEAN)
    # ==========================================
    # Convert pixels > 127 to True (1), and pixels <= 127 to False (0)
    gt_bool = (gt_mask > 127).astype(np.bool_)
    classic_bool = (classic_mask > 127).astype(np.bool_)
    yolo_bool = (yolo_mask > 127).astype(np.bool_)

    # ==========================================
    # 5. CALCULATE STATISTICAL METRICS
    # ==========================================
    # Run our math function for the Classic approach
    c_iou, c_dice, c_prec, c_rec, classic_error_map = calculate_statistical_metrics(gt_bool, classic_bool)

    # Run our math function for the Deep Learning (YOLO) approach
    y_iou, y_dice, y_prec, y_rec, yolo_error_map = calculate_statistical_metrics(gt_bool, yolo_bool)

    # ==========================================
    # 6. PRINT RESULTS TABLE FOR PDF REPORT
    # ==========================================
    print("\n" + "=" * 50)
    print("📊 EVALUATION RESULTS: CLASSIC VS. YOLO 📊")
    print("=" * 50)
    print(f"{'Metric':<15} | {'Classic CV':<15} | {'YOLOv8-Seg':<15}")
    print("-" * 50)
    print(f"{'IoU':<15} | {c_iou * 100:>6.2f}%         | {y_iou * 100:>6.2f}%")
    print(f"{'Dice Score':<15} | {c_dice * 100:>6.2f}%         | {y_dice * 100:>6.2f}%")
    print(f"{'Precision':<15} | {c_prec * 100:>6.2f}%         | {y_prec * 100:>6.2f}%")
    print(f"{'Recall':<15} | {c_rec * 100:>6.2f}%         | {y_rec * 100:>6.2f}%")
    print("=" * 50 + "\n")

    # ==========================================
    # 7. VISUAL COMPARISON PLOT
    # ==========================================
    plt.figure(figsize=(16, 10))

    # Row 1: The Truth
    plt.subplot(2, 3, 2)
    plt.title("Ground Truth (Manual Label)")
    plt.imshow(gt_mask, cmap='gray')
    plt.axis('off')

    # Row 2: Classic Approach
    plt.subplot(2, 3, 4)
    plt.title("Classic CV Mask")
    plt.imshow(classic_mask, cmap='gray')
    plt.axis('off')

    plt.subplot(2, 3, 5)
    plt.title(f"Classic Error Map\nIoU: {c_iou:.3f} | Dice: {c_dice:.3f}")
    plt.imshow(cv2.cvtColor(classic_error_map, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    # Row 2 (Right side): YOLO Approach
    plt.subplot(2, 3, 6)
    plt.title("YOLOv8 Mask")
    plt.imshow(yolo_mask, cmap='gray')
    plt.axis('off')

    plt.subplot(2, 3, 3)  # Placed here to balance the layout
    plt.title(f"YOLO Error Map\nIoU: {y_iou:.3f} | Dice: {y_dice:.3f}")
    plt.imshow(cv2.cvtColor(yolo_error_map, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    # Add a legend to explain the colors
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='green', label='Match (True Positive)'),
                       Patch(facecolor='red', label='Over-Drawn (False Positive)'),
                       Patch(facecolor='blue', label='Missed (False Negative)')]
    plt.legend(handles=legend_elements, loc='lower right', bbox_to_anchor=(1.5, 0))

    plt.tight_layout()
    plt.savefig("Head_to_Head_Evaluation.png")
    plt.show()


if __name__ == '__main__':
    # ==========================================
    # YOUR PATHS GO HERE:
    # ==========================================
    # 1. The original raw image
    img_path = r"C:\Users\moti\PycharmProjects\DendritesCV\dendrites_cv\easy\Ag_1e-9__02_021.tif"

    # 2. The manual Ground Truth downloaded from Roboflow
    gt_path = r"C:\path\to\your\roboflow\Ag_1e-9__02_021_mask.png"

    # 3. The mask you generated using our Classic approach script
    classic_path = r"C:\Users\moti\PycharmProjects\DendritesCV\dendrites_cv\classic_results\mask_Ag_1e-9__02_021.tif"

    # 4. Your trained YOLO model
    yolo_model = r"C:\Users\moti\Desktop\Phyton projects\imageproccesing\FINAL PROJECT\Pictures\runs\segment\train3\weights\best.pt"

    # Run the ultimate evaluation!
    evaluate_master_pipeline(img_path, gt_path, classic_path, yolo_model)