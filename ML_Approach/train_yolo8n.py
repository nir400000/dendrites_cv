from ultralytics import YOLO
from roboflow import Roboflow

# ==========================================
# 1. Download Dataset
# ==========================================
print("Downloading dataset from Roboflow...")

# PASTE YOUR ACTUAL API KEY HERE
rf = Roboflow(api_key="h91eWpgNBTXTgijT7IiR")
project = rf.workspace("motis-workspace").project("dendrite-segmentation")
version = project.version(1)
dataset = version.download("yolov8")


def train_model():
    # ==========================================
    # 2. Load the Model
    # ==========================================
    # We load the 'nano' segmentation model (yolov8n-seg.pt)
    # It is lightweight, extremely fast, and great for our dataset.
    print("Loading YOLOv8 Nano Segmentation Model...")
    model = YOLO('yolov8n-seg.pt')

    # ==========================================
    # 3. Train the Model
    # ==========================================
    # epochs=50: The model will look at the entire dataset 50 times to learn.
    # imgsz=640: The resolution we defined earlier in Roboflow.
    # data: The path to the configuration file downloaded from Roboflow.
    print("Starting the training process...")
    results = model.train(
        data=f"{dataset.location}/data.yaml",
        epochs=50,
        imgsz=640,
        plots=True  # Generates graphs of the learning progress
    )

    print("Training complete! The best model weights are saved automatically in the 'runs' folder.")


# Start the main script execution
if __name__ == '__main__':
    train_model()