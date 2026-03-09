import cv2
import os
import numpy as np


# Function to dynamically crop metadata bar and convert to PNG
def process_and_convert_images(input_folder, output_folder):
    # Check if the output folder exists.
    # If not, create it to save the new images.
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Loop through all the files in the input folder.
    for filename in os.listdir(input_folder):

        # Check if the file is a .tif image.
        # We only want to process the raw microscope images.
        if filename.lower().endswith(".tif"):

            # Build the full path and read the image.
            # We read it normally, and also as grayscale for math calculations.
            img_path = os.path.join(input_folder, filename)
            image_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            original_image = cv2.imread(img_path)

            # Check if the images were loaded correctly.
            if image_gray is not None and original_image is not None:
                # Get the height and width of the image.
                height, width = image_gray.shape

                # 1. Calculate the average brightness of every single row.
                row_means = np.mean(image_gray, axis=1)

                # 2. The metadata bar is always at the very bottom.
                # We will only look at the bottom 20% of the image.
                start_y = int(height * 0.8)
                bottom_portion_means = row_means[start_y:]

                # 3. Calculate the difference between consecutive rows.
                differences = np.diff(bottom_portion_means)

                # 4. Find the exact row with the BIGGEST DROP in brightness.
                # This indicates the start of the black text bar.
                bar_start_index = np.argmin(differences)

                # 5. Calculate the exact Y coordinate in the original image.
                cut_y = start_y + bar_start_index

                # 6. Crop the image from the top all the way down to the cut line.
                cropped_image = original_image[0:cut_y, 0:width]

                # --- CRITICAL CHANGE FOR ROBOFLOW ---
                # Change the file extension from .tif to .png
                # We split the name and add .png to the end.
                name_without_ext = os.path.splitext(filename)[0]
                new_filename = name_without_ext + ".png"

                # Save the new cropped image to the output folder as PNG.
                output_path = os.path.join(output_folder, new_filename)
                cv2.imwrite(output_path, cropped_image)

                # Print a success message showing the new file name.
                print(f"Cropped and converted successfully: {new_filename}")


# Start the main script execution
if __name__ == "__main__":
    # Define the names of the input folders.
    folder_1_input = "Easy"
    folder_2_input = "Hard"

    # Define the names of the output folders.
    # We create new folders specifically for the PNG files.
    folder_1_output = "Easy_Cropped_PNG"
    folder_2_output = "Hard_Cropped_PNG"

    # Process the first folder (East).
    print("Processing 'East' folder to PNG...")
    process_and_convert_images(folder_1_input, folder_1_output)

    # Process the second folder (Hard).
    print("Processing 'Hard' folder to PNG...")
    process_and_convert_images(folder_2_input, folder_2_output)

    # Print a final message when everything is done.
    print("All images successfully cropped and converted to PNG! Ready for Roboflow.")