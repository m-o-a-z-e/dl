import torch

# Paths
TRAIN_DATA_PATH = 'M:/draft/data/fer2013/train'
TEST_DATA_PATH = 'M:/draft/data/fer2013/test'
MODEL_SAVE_PATH = 'M:/draft/checkpoints/resnet18_fer2013.pth'

# Hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 25
NUM_CLASSES = 7
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Classes
CLASS_NAMES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']