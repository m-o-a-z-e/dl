from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import src.config as config

def get_data_loaders():
    # 1. Define Transforms
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # 2. Load Datasets
    train_dataset = datasets.ImageFolder(root=config.TRAIN_DATA_PATH, transform=train_transforms)
    val_dataset = datasets.ImageFolder(root=config.TEST_DATA_PATH, transform=val_transforms)

    # 3. Create Loaders
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2)

    return train_loader, val_loader