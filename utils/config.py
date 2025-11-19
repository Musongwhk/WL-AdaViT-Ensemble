# config.py
import os
import torch

class Config:
    def __init__(self, args, exp_root, data_obj):
        self.IMG_HEIGHT = data_obj.shape[0]
        self.IMG_WIDTH = data_obj.shape[1]
        self.NUM_TARGETS = args.out_dim

        self.BATCH_SIZE = args.batch_size
        self.EPOCHS = args.epochs
        self.LEARNING_RATE = args.lr
        self.WEIGHT_DECAY = args.weight_decay

        self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.MODEL_SAVE_PATH = os.path.join(exp_root, "ckpt", f"{args.model}_best.pt")
