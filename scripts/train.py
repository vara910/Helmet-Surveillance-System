import os
import yaml
import cv2
import numpy as np
from src.models.trainer import Trainer
from src.utils.io import load_data
from src.config import Config

def main():
    # Load configuration
    config_path = os.path.join(os.path.dirname(__file__), '../configs/default.yaml')
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    # Load training data
    train_data, val_data = load_data(config['data'])

    # Initialize the Trainer
    trainer = Trainer(config)

    # Start training
    trainer.train(train_data, val_data)

if __name__ == "__main__":
    main()