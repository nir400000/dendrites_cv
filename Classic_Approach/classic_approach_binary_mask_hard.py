import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import glob


def create_refined_dendrite_mask(image_path, output_dir):
    # ==========================================
    # 0. DIRECTORY-BASED ROUTING LOGIC
    # ==========================================
    # Check the absolute path to see if the image is in the 'easy' folder.
    # This automatically sets the behavior without needing to change code.
    if 'easy' in image_path.lower():
        block_size = 61
    else:
        # If it's not in the easy folder, we assume it's in the hard folder.
        block_size = 31

    # ==========================================
    # 1. LOAD AND PREPARE
    # ==========================================
    # Read the image file into a grayscale matrix (0 flag).
    # This converts all colors into simple brightness numbers from 0 to 255.
    img = cv2.imread(image_path, 0)

    # Safety check: If the image didn't load, stop and print an error.
    if img is None:
        print(f"Error: Image not found at {image_path}")
        return

    # Slice the matrix to crop out the bottom 100 rows.
    # This completely removes the bright substrate line at the bottom.
    img_cropped = img[:-100, :]

    # ==========================================
    # 2. CONTRAST BOOST & NOISE REDUCTION
    # ==========================================
    # Apply a Bilateral Filter matrix operation.
    # This blurs the background noise but stops blurring when it hits a sharp edge.
    denoised = cv2.bilateralFilter(img_cropped, 9, 75, 75)

    # Setup CLAHE to calculate contrast adjustments in small 16x16 pixel grids.
    # This prevents bright spots from ruining the contrast of dark areas.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))

    # Apply the CLAHE math to the denoised image matrix.
    # The dim branches at the top and left will now appear much brighter.
    enhanced_img = clahe.apply(denoised)

    # ==========================================
    # 3. ADAPTIVE LOCAL THRESHOLDING
    # ==========================================
    # Calculate a unique white/black cutoff for a local pixel window.
    # We use our dynamic block_size variable (31 or 61) depending on the folder!
    binary = cv2.adaptiveThreshold(enhanced_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block_size, -5)

    # ==========================================
    # 4. LIGHT MORPHOLOGICAL RECONNECTION
    # ==========================================
    # Create a small 3x3 digital brush (kernel) shaped like an ellipse.
    # We use this matrix to scrub the binary image.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    # Morphological Opening: Erase stray white pixels.
    # It shrinks white areas by 1 pixel, destroying tiny dots, then grows the rest back.
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    # Morphological Closing: Bridge internal gaps.
    # It grows white areas to connect broken branches, then shrinks them back.
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

    # ==========================================
    # 5. GEOMETRIC FILTERING (THE FIX FOR THE DOTS)
    # ==========================================
    # Scan the binary matrix to find the mathematical outlines (contours).
    # RETR_EXTERNAL ensures we only grab the outer shells of the white blobs.
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Create a totally black matrix matching our cropped image dimensions.
    # This acts as our clean slate to draw the final result.
    final_mask = np.zeros_like(img_cropped)

    # Loop through every single shape we found in the image.
    for contour in contours:
        # Calculate the mathematical area (total white pixels) of the shape.
        area = cv2.contourArea(contour)

        # Calculate a straight, upright bounding box around the shape.
        # This gives us the starting X/Y coordinates, the width, and the height (h).
        x, y, w, h = cv2.boundingRect(contour)

        # Dual-condition check: Is the shape large enough AND tall enough?
        # A height > 15 pixels ensures we keep dendrites but drop the short noise dots.
        if area > 500 and h > 15:
            # Draw the approved shape onto our black canvas.
            # The -1 thickness argument fills the entire shape with solid white.
            cv2.drawContours(final_mask, [contour], -1, 255, -1)

    # ==========================================
    # 6. SAVE RESULTS (NO POPUPS)
    # ==========================================
    # Extract just the file name (e.g., "70nm_image.tif")
    base_filename = os.path.basename(image_path)

    # Save the pure binary mask (useful for evaluation scripts later)
    mask_output_path = os.path.join(output_dir, f"mask_{base_filename}")
    cv2.imwrite(mask_output_path, final_mask)

    # Set up a visual plot to document the three main stages.
    plt.figure(figsize=(18, 6))

    plt.subplot(1, 3, 1)
    plt.title(f'Original Cropped ({base_filename})')
    plt.imshow(img_cropped, cmap='gray')

    plt.subplot(1, 3, 2)
    plt.title(f'Enhanced & Adaptive Binary (Block: {block_size})')
    plt.imshow(binary, cmap='gray')

    plt.subplot(1, 3, 3)
    plt.title('Final Clean Mask')
    plt.imshow(final_mask, cmap='gray')

    # Save the 3-panel plot to the hard drive instead of showing it on screen.
    plot_output_path = os.path.join(output_dir, f"plot_{base_filename}.png")
    plt.savefig(plot_output_path)

    # Close the plot to free up computer RAM before the next image loads!
    plt.close()

    print(f"Successfully processed and saved: {base_filename}")


def process_entire_dataset():
    # ==========================================
    # BATCH PROCESSING RUNNER
    # ==========================================
    # Define the absolute paths to your structured dataset directories.
    easy_dir = r"C:\Users\moti\PycharmProjects\DendritesCV\dendrites_cv\easy"
    hard_dir = r"C:\Users\moti\PycharmProjects\DendritesCV\dendrites_cv\hard"

    # Define an output folder where all the results will be saved.
    output_dir = r"C:\Users\moti\PycharmProjects\DendritesCV\dendrites_cv\classic_results"

    # If the output folder doesn't exist yet, create it automatically.
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory at: {output_dir}")

    # --- PROCESS EASY FOLDER ---
    # Grab all .tif and .jpg files from the easy folder.
    easy_images = glob.glob(os.path.join(easy_dir, "*.tif")) + glob.glob(os.path.join(easy_dir, "*.jpg"))
    if easy_images:
        print(f"--- Starting batch process for {len(easy_images)} EASY images ---")
        for img_path in easy_images:
            create_refined_dendrite_mask(img_path, output_dir)

    # --- PROCESS HARD FOLDER ---
    # Grab all .tif and .jpg files from the hard folder.
    hard_images = glob.glob(os.path.join(hard_dir, "*.tif")) + glob.glob(os.path.join(hard_dir, "*.jpg"))
    if hard_images:
        print(f"\n--- Starting batch process for {len(hard_images)} HARD images ---")
        for img_path in hard_images:
            create_refined_dendrite_mask(img_path, output_dir)

    print("\nBatch processing complete! Check the 'classic_results' folder.")


if __name__ == '__main__':
    # Execute the master function!
    process_entire_dataset()