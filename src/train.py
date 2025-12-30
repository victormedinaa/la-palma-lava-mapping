import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from .dataset import SegmentationDataset
from .model import FractalTransUNet
import os

class Trainer:
    def __init__(self, data_root='./ImagenesMonedas', batch_size=4, lr=1e-4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Trainer initialized on device: {self.device}")
        
        self.batch_size = batch_size
        self.lr = lr
        
        train_img_dir = f"{data_root}/train/images"
        train_lbl_dir = f"{data_root}/labels"
        valid_img_dir = f"{data_root}/valid/images"
        
        # Simple check to ensure data path is valid
        if not os.path.exists(train_img_dir):
            print("Warning: Data directory not found. Please check your config.")
            self.train_loader = None
            self.val_loader = None
        else:
            self.train_ds = SegmentationDataset(train_img_dir, train_lbl_dir, image_size=(256, 256))
            self.val_ds = SegmentationDataset(valid_img_dir, train_lbl_dir, image_size=(256, 256))
            
            self.train_loader = DataLoader(self.train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
            self.val_loader = DataLoader(self.val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

        self.model = FractalTransUNet(in_channels=3, out_channels=1).to(self.device)
        
        # Using AdamW as it generally handles weight decay better than standard Adam
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.criterion = nn.BCELoss()
        
        # Warm restarts help explore the loss landscape better
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=10, T_mult=2)

    def train_epoch(self, epoch):
        self.model.train()
        epoch_loss = 0
        
        if self.train_loader is None:
            # Placeholder for testing pipeline connectivity without data
            return 0.5
        
        for i, (images, masks) in enumerate(self.train_loader):
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            loss.backward()
            self.optimizer.step()
            
            epoch_loss += loss.item()
            
        return epoch_loss / len(self.train_loader)

    def validate(self):
        self.model.eval()
        val_loss = 0
        
        if self.val_loader is None:
            return 0.5
            
        with torch.no_grad():
            for images, masks in self.val_loader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                val_loss += loss.item()
                
        return val_loss / len(self.val_loader)

    def save_checkpoint(self, path="model_checkpoint.pth"):
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")
