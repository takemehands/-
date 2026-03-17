import torch
import torchvision.transforms as T
from torchvision.datasets import Cityscapes
from torch.utils.data import DataLoader
import numpy as np
from torchvision.models.segmentation import lraspp_mobilenet_v3_large, LRASPP_MobileNet_V3_Large_Weights

def get_model(num_classes):
    weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT 
    model = lraspp_mobilenet_v3_large(weights=weights) 
    model.classifier.low_classifier = torch.nn.Conv2d(40, num_classes, 1)
    model.classifier.high_classifier = torch.nn.Conv2d(128, num_classes, 1)
    return model

def cityscapes_transforms(image, target):
    resize = T.Resize((512, 1024)) 
    image = T.ToTensor()(resize(image))    
    target = torch.as_tensor(np.array(resize(target)), dtype=torch.long)
    return image, target

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"当前使用的计算设备: {device}")
    train_dataset = Cityscapes(
        root='./cityscapes_data', 
        split='train', 
        mode='fine', 
        target_type='semantic', 
        transforms=cityscapes_transforms
    )
    val_dataset = Cityscapes(
        root='./cityscapes_data', 
        split='val',              
        mode='fine', 
        target_type='semantic', 
        transforms=cityscapes_transforms
    )
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=8,        
        shuffle=True,        
        num_workers=12,      
        pin_memory=True
    )
    val_dataloader = DataLoader(
        val_dataset, 
        batch_size=8,        
        shuffle=False,       
        num_workers=12,      
        pin_memory=True
    )
    num_classes = 35 
    model = get_model(num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=255)

    print(f"数据准备完毕: 训练集 {len(train_dataset)} 张, 验证集 {len(val_dataset)} 张\n")
    print("开始训练")
    
    best_val_loss = float('inf') 

    for epoch in range(1, 6):
        model.train() 
        epoch_train_loss = 0.0
        
        for step, (images, targets) in enumerate(train_dataloader):
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(images)['out']
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
            if step % 10 == 0:
                print(f"Epoch: [{epoch}/5], Step: {step}, 当前批次 Train Loss: {loss.item():.4f}")
        avg_train_loss = epoch_train_loss / len(train_dataloader)
        print(f"\n--- Epoch {epoch} 训练结束 | 平均 Train Loss: {avg_train_loss:.4f} ---")

        model.eval() 
        epoch_val_loss = 0.0
        
        print(f"开始进行 Epoch {epoch} 的验证集评估...")
        with torch.no_grad(): 
            for val_images, val_targets in val_dataloader:
                val_images, val_targets = val_images.to(device), val_targets.to(device)
                val_outputs = model(val_images)['out']
                v_loss = criterion(val_outputs, val_targets)
                epoch_val_loss += v_loss.item()
                
        avg_val_loss = epoch_val_loss / len(val_dataloader)
        print(f"=== Epoch {epoch} 验证结束 | 平均 Val Loss: {avg_val_loss:.4f} ===\n")
        torch.save(model.state_dict(), f"mobilenet_v3_cityscapes_epoch_{epoch}.pth")
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "mobilenet_v3_cityscapes_best.pth")
            print(f"发现更低的 Val Loss，已更新最佳权重文件 'mobilenet_v3_cityscapes_best.pth'")
        print("-" * 50)
if __name__ == "__main__":
    train()