import argparse
import torch
from src.train import Trainer
import time

def main():
    parser = argparse.ArgumentParser(description="FractalTransUNet Training Pipeline")
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning Rate')
    parser.add_argument('--data_dir', type=str, default='./ImagenesMonedas', help='Dataset path')
    args = parser.parse_args()

    print("Training Configuration")
    print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print(f"Epochs: {args.epochs}, Batch Size: {args.batch_size}, LR: {args.lr}")
    
    trainer = Trainer(data_root=args.data_dir, batch_size=args.batch_size, lr=args.lr)
    
    print("\nStarting Training Protocol...")
    start_time = time.time()
    
    try:
        for epoch in range(args.epochs):
            loss = trainer.train_epoch(epoch)
            val_loss = trainer.validate()
            trainer.scheduler.step()
            
            print(f"Epoch [{epoch+1}/{args.epochs}] | Train Loss: {loss:.4f} | Val Loss: {val_loss:.4f} | LR: {trainer.scheduler.get_last_lr()[0]:.2e}")
            
            # Save best model logic could go here
            if epoch % 10 == 0:
                trainer.save_checkpoint(f"checkpoints/ftunet_ep{epoch}.pth")
                
    except KeyboardInterrupt:
        print("\nTraining interrupted.")
        
    print("\n============================================================")
    print(f"Training Complete. Time: {(time.time() - start_time)/60:.2f} mins")
    trainer.save_checkpoint("checkpoints/ftunet_final.pth")

if __name__ == "__main__":
    if not torch.os.path.exists("checkpoints"):
        torch.os.makedirs("checkpoints")
    main()
