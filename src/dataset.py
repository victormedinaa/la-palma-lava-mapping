import os
import torch
from torch.utils.data import Dataset
from torchvision.io import read_image, ImageReadMode
import torchvision.transforms as T

class SegmentationDataset(Dataset):
    """
    A robust dataset class for semantic segmentation tasks.
    Handles image and mask loading, resizing, and normalization.
    """
    def __init__(self, data_dir: str, label_dir: str, image_size: tuple = (512, 512)):
        self.data_dir = data_dir
        self.label_dir = label_dir
        self.image_size = image_size
        
        # Ensure directories exist
        if not os.path.exists(data_dir) or not os.path.exists(label_dir):
            raise FileNotFoundError(f"Data directory {data_dir} or Label directory {label_dir} not found.")

        # Filter for valid image files
        self.files = [
            os.path.splitext(f)[0] 
            for f in os.listdir(data_dir) 
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        
        self.transform = T.Resize(image_size)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_name = self.files[idx]
        img_path = os.path.join(self.data_dir, f"{file_name}.png") # Assuming png based on notebook
        mask_path = os.path.join(self.label_dir, f"{file_name}_mask.png")
        
        # Graceful fallback for extensions if needed, but keeping strict for now based on notebook
        if not os.path.exists(img_path):
             # Try other extensions or fail
             pass

        # Read Image (RGB) and Mask (Grayscale)
        image = read_image(img_path, mode=ImageReadMode.RGB)
        mask = read_image(mask_path, mode=ImageReadMode.GRAY)
        
        # Resize
        image = self.transform(image)
        mask = self.transform(mask)
        
        # Convert to float and normalize
        image = image.float() / 255.0
        mask = mask.float()
        
        # Binary mask thresholding
        mask = torch.round(mask / 255.0) # Ensure 0 or 1
        
        return image, mask
