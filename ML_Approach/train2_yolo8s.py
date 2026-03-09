from ultralytics import YOLO
from roboflow import Roboflow

# ==========================================
# 1. Download Dataset (Version 2)
# ==========================================
print("Downloading V2 dataset from Roboflow...")

# We use your API key to authenticate with Roboflow.
# We pull version 2 which contains our new Augmentations (Blur, Brightness).
rf = Roboflow(api_key="h91eWpgNBTXTgijT7IiR")
project = rf.workspace("motis-workspace").project("dendrite-segmentation")
version = project.version(2)
dataset = version.download("yolov8")


def train_model():
    # ==========================================
    # 2. Load the Heavy Model
    # ==========================================
    # We upgrade to the 'Small' segmentation model (yolov8s-seg.pt).
    # It has significantly more parameters to learn the complex fractal edges.
    print("Loading YOLOv8 Small Segmentation Model...")
    model = YOLO('yolov8s-seg.pt')

    # ==========================================
    # 3. Train the Model (Isolated Directory)
    # ==========================================
    print("Starting the heavy training process on RTX 3090...")

    # The 'project' and 'name' parameters are critical here.
    # They force YOLO to save everything in a brand new path.
    # Your original baseline model in the default 'runs' folder is 100% safe.
    results = model.train(
        data=f"{dataset.location}/data.yaml",
        epochs=200,                # Train longer to reach higher accuracy
        imgsz=800,                 # High resolution to capture small dendrite details
        device=0,                  # Force PyTorch to use the RTX 3090 GPU
        retina_masks=True,         # Fixes the "Minecraft" blocky mask issue
        plots=True,                # Generates accuracy graphs for your final report
        project="YOLO_V2_Heavy",   # Creates a NEW main folder for this run
        name="train_v2_model"      # Creates a NEW sub-folder for these specific weights
    )

    print("Training complete! The heavy model is saved safely in 'YOLO_V2_Heavy/train_v2_model'.")


# Start the main script execution
if __name__ == '__main__':
    train_model()