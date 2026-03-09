import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import morphology
import os
import glob


def surgical_loop_sniper(raw_skeleton):
    """
    Finds every closed loop in the skeleton and acts like a sniper.
    It locates the exact 'merge point' (the top of the loop)
    and cuts it, guaranteeing a 0-loop binary tree.
    """
    # Create a working copy of the skeleton matrix to avoid destroying the original.
    tree_skeleton = raw_skeleton.copy()

    # RETR_TREE scans the image and builds a map of relationships (hierarchy).
    # It tells us which contours are outside shells, and which are INSIDE holes (loops).
    contours, hierarchy = cv2.findContours(tree_skeleton, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

    # Check if we actually found any contours before proceeding.
    if hierarchy is not None:
        # Loop through every contour we found.
        for i in range(len(contours)):
            # hierarchy[0][i] contains data about the contour. Index 3 is its "parent".
            parent_idx = hierarchy[0][i][3]

            # If the contour has a parent (not -1), it means it is trapped inside a loop!
            if parent_idx != -1:
                hole_contour = contours[i]

                # Find the TOP-MOST point of this hole (Minimum Y coordinate).
                # Because dendrites grow upwards, the top is exactly where two branches merged!
                top_point = min(hole_contour, key=lambda p: p[0][1])[0]
                tx, ty = top_point

                # SNIP THE WIRE: Draw a small black circle over the merge point.
                # A radius of 2 ensures we completely break diagonal pixel connections.
                cv2.circle(tree_skeleton, (tx, ty), 2, 0, -1)

    # Convert the array back to 1s and 0s for the final smoothing.
    bool_mask = tree_skeleton // 255

    # Run the skeletonize algorithm one last time.
    # This smooths out the rough edges where our sniper bullet hit.
    clean_tree = morphology.skeletonize(bool_mask)

    # Convert back to standard 255 (white) pixel values.
    return (clean_tree * 255).astype(np.uint8)


def generate_skeleton_from_mask(mask_path, output_dir):
    # ==========================================
    # 1. LOAD THE BINARY MASK
    # ==========================================
    # Read the pre-made binary mask image into a grayscale matrix.
    # This can be the output from YOLO or the Classic approach.
    binary_mask = cv2.imread(mask_path, 0)

    # Safety check: If the path is wrong, print an error and stop.
    if binary_mask is None:
        print(f"Error: Mask not found at {mask_path}")
        return

    # Just in case the mask has soft gray edges, force it to be strictly black (0) and white (255).
    _, strict_binary = cv2.threshold(binary_mask, 127, 255, cv2.THRESH_BINARY)

    # ==========================================
    # 2. RAW SKELETONIZATION
    # ==========================================
    print(f"Processing: {os.path.basename(mask_path)}")

    # Divide by 255 to turn the matrix into pure Boolean values (1s and 0s).
    # The skimage skeletonize algorithm requires this format.
    bool_mask = strict_binary // 255

    # Extract the highly detailed raw skeleton (this will still contain some loops).
    raw_skeleton_bool = morphology.skeletonize(bool_mask)

    # Convert the boolean skeleton back to an image format (0 and 255).
    raw_skeleton = (raw_skeleton_bool * 255).astype(np.uint8)

    # ==========================================
    # 3. TOPOLOGICAL FIX (0 LOOPS)
    # ==========================================
    # Send the raw skeleton to our custom sniper function.
    # It will find any merged branches and cut them to ensure a pure tree structure.
    final_tree_skeleton = surgical_loop_sniper(raw_skeleton)

    # ==========================================
    # 4. CREATE VISUAL OVERLAY
    # ==========================================
    # Create a dark gray version of the original mask to use as a background.
    # We use 50 so it's visible but doesn't overpower the bright green skeleton.
    gray_background = (strict_binary // 255) * 50

    # Convert the single-channel gray background into a 3-channel RGB canvas.
    overlay_img = cv2.cvtColor(gray_background.astype(np.uint8), cv2.COLOR_GRAY2RGB)

    # Wherever our final skeleton is white (255), paint that pixel bright green [0, 255, 0] on the canvas.
    overlay_img[final_tree_skeleton == 255] = [0, 255, 0]

    # ==========================================
    # 5. SAVE AND PLOT
    # ==========================================
    base_filename = os.path.basename(mask_path)

    # Set up a visual plot to document the transformation.
    plt.figure(figsize=(18, 6))

    plt.subplot(1, 3, 1)
    plt.title('1. Input Binary Mask')
    plt.imshow(strict_binary, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title('2. Pure Tree Skeleton (Sniper applied)')
    plt.imshow(final_tree_skeleton, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title('3. Skeleton Overlay on Mask')
    plt.imshow(overlay_img)
    plt.axis('off')

    # Save the plot to the hard drive so you can use it in your final report.
    plot_output_path = os.path.join(output_dir, f"skeleton_plot_{base_filename}.png")
    plt.savefig(plot_output_path)

    # Clear the computer's RAM memory before loading the next image.
    plt.close()


def process_all_masks():
    # ==========================================
    # BATCH PROCESSING RUNNER
    # ==========================================
    # Define the folder where your binary masks are saved.
    # (Change this to wherever your YOLO masks or Classic masks are stored).
    input_masks_dir = r"C:\Users\moti\PycharmProjects\DendritesCV\dendrites_cv\classic_results"

    # Define a folder to save the final skeletons and plots.
    output_dir = r"C:\Users\moti\PycharmProjects\DendritesCV\dendrites_cv\final_skeletons"

    # If the output folder doesn't exist, create it.
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Grab all PNG and TIF files inside the input directory.
    mask_files = glob.glob(os.path.join(input_masks_dir, "mask_*.png")) + glob.glob(
        os.path.join(input_masks_dir, "mask_*.tif"))

    if not mask_files:
        print("No masks found! Make sure the input_masks_dir path is correct.")
        return

    print(f"Found {len(mask_files)} masks. Starting skeletonization batch...")

    # Loop through every mask and process it.
    for mask_path in mask_files:
        generate_skeleton_from_mask(mask_path, output_dir)

    print(f"\nAll done! Skeletons saved to: {output_dir}")


if __name__ == '__main__':
    # Start the program!
    process_all_masks()