import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import morphology
from ultralytics import YOLO


def surgical_loop_sniper(raw_skeleton):
    """
    Finds every closed loop in the skeleton and acts like a sniper.
    It locates the exact 'merge point' (the top of the loop)
    and cuts it, guaranteeing a 0-loop binary tree.
    """
    tree_skeleton = raw_skeleton.copy()
    contours, hierarchy = cv2.findContours(tree_skeleton, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

    if hierarchy is not None:
        for i in range(len(contours)):
            parent_idx = hierarchy[0][i][3]
            # If it's a hole inside a loop
            if parent_idx != -1:
                hole_contour = contours[i]
                # Find the TOP-MOST point (merge point of the growing branches)
                top_point = min(hole_contour, key=lambda p: p[0][1])[0]
                tx, ty = top_point
                # Snip the merge point to break the loop
                cv2.circle(tree_skeleton, (tx, ty), 2, 0, -1)

    bool_mask = tree_skeleton // 255
    clean_tree = morphology.skeletonize(bool_mask)
    return (clean_tree * 255).astype(np.uint8)


def build_forest_of_trees():
    # ==========================================
    # 1. Paths Setup & YOLO Inference
    # ==========================================
    model_path = r"C:\Users\moti\Desktop\Phyton projects\imageproccesing\FINAL PROJECT\Pictures\runs\segment\train3\weights\best.pt"
    test_image_path = r"C:\Users\moti\Desktop\Phyton projects\imageproccesing\FINAL PROJECT\Pictures\Dendrite-Segmentation-1\test\images\70nm_diameter_100nm_pitch_010_png.rf.d4bdf64acc280d3db252b5cd262298f9.jpg"

    print("Loading YOLO model...")
    model = YOLO(model_path)
    results = model.predict(source=test_image_path, conf=0.5, save=False, retina_masks=True)

    original_img = cv2.imread(test_image_path, 0)
    original_height, original_width = original_img.shape[:2]

    if results[0].masks is None:
        print("No dendrites detected!")
        return

    masks_data = results[0].masks.data.cpu().numpy()
    combined_yolo_mask = np.any(masks_data, axis=0).astype(np.uint8)
    yolo_mask = cv2.resize(combined_yolo_mask, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
    yolo_mask = yolo_mask * 255

    safe_yolo_envelope = cv2.dilate(yolo_mask, np.ones((15, 15), np.uint8), iterations=1)

    # ==========================================
    # 2. Classic CV: Otsu Thresholding
    # ==========================================
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced_img = clahe.apply(original_img)

    pixels_in_roi = enhanced_img[safe_yolo_envelope == 255]
    otsu_val, _ = cv2.threshold(pixels_in_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    _, binary_mask = cv2.threshold(enhanced_img, otsu_val, 255, cv2.THRESH_BINARY)
    filtered_dendrites = cv2.bitwise_and(binary_mask, safe_yolo_envelope)

    # ==========================================
    # 3. THE FIX: Severing the Anode Base
    # ==========================================
    # Find the thick horizontal line at the very bottom
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (80, 2))
    anode_base_line = cv2.morphologyEx(filtered_dendrites, cv2.MORPH_OPEN, horizontal_kernel)
    anode_base_line = cv2.dilate(anode_base_line, np.ones((4, 1), np.uint8), iterations=1)

    # Subtract the base. Now the dendrites are physically disconnected from each other!
    forest_mask = cv2.subtract(filtered_dendrites, anode_base_line)

    # ==========================================
    # 4. Morphology: Prevent "Hand-Holding"
    # ==========================================
    # We use (3, 5) - Narrow and tall.
    # It bridges vertical gaps within the tree, but doesn't merge adjacent trees!
    kernel_connect = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5))
    connected_mask = cv2.morphologyEx(forest_mask, cv2.MORPH_CLOSE, kernel_connect)

    kernel_cut = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    separated_mask = cv2.morphologyEx(connected_mask, cv2.MORPH_OPEN, kernel_cut)

    # Lowered threshold to 30 to save the little standalone dendrites at the bottom
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(separated_mask, connectivity=8)
    natural_branches_mask = np.zeros_like(separated_mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= 30:
            natural_branches_mask[labels == i] = 255

    # ==========================================
    # 5. Skeletonize the Forest
    # ==========================================
    print("Extracting independent skeletons...")
    bool_mask = natural_branches_mask // 255
    raw_skeleton_bool = morphology.skeletonize(bool_mask)
    raw_skeleton = (raw_skeleton_bool * 255).astype(np.uint8)

    print("Executing Topological Sniper on remaining internal loops...")
    final_tree_skeleton = surgical_loop_sniper(raw_skeleton)

    # ==========================================
    # 6. Visualization
    # ==========================================
    overlay_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)
    overlay_img[final_tree_skeleton == 255] = [0, 255, 0]

    plt.figure(figsize=(24, 6))

    plt.subplot(1, 4, 1)
    plt.title("1. Base Removed (Stand-alone roots)")
    plt.imshow(forest_mask, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 4, 2)
    plt.title("2. Narrow Morph (No Side-Merging)")
    plt.imshow(natural_branches_mask, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 4, 3)
    plt.title("3. Forest of Pure Skeletons")
    plt.imshow(final_tree_skeleton, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 4, 4)
    plt.title("4. Trees Overlay on Original")
    plt.imshow(overlay_img)
    plt.axis('off')

    plt.tight_layout()
    plt.savefig("Forest_Of_Trees.png")
    plt.show()


if __name__ == '__main__':
    build_forest_of_trees()