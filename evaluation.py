from momentfm import MOMENTPipeline
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import sys
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from args import *
from load_data import get_data
import shutil
import argparse
from datetime import datetime
import os
import logging
from load_data import get_data
from tqdm import tqdm

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

model = MOMENTPipeline.from_pretrained(
    '/mnt/beegfs/projects/ywu60/moment_large',
    model_kwargs={
        'task_name': 'classification',
        'n_channels': 1,
        'num_class': 2,
    }
    )

model.init()
# model = model.to(self.device)
model.load_state_dict(torch.load('/mnt/beegfs/home/ywu60/model_important/AF_stanford_whole.pth',
map_location=device))


# data_numpy = np.load('/mnt/beegfs/home/ywu60/AF_dataset/stanford_data.npy')
# print(data_numpy.shape)
# sys.exit()

print('TESTING UCLA DATASET')

model = model.to(device)

# data_path, label_path, batch_size, task, resample, resample_num

print(sum(p.numel() for p in model.parameters()))
test_dataset = get_data('/mnt/beegfs/home/ywu60/dataset/stanford_dataset/X_test.npy', 
'/mnt/beegfs/home/ywu60/dataset/stanford_dataset/y_test.npy', 256, 'classification', False, 1000)

def evaluate(model, dataloader):
    model.eval()
    all_labels = []
    all_preds = []
    with torch.no_grad():  # No gradient computation
        # Wrap the dataloader with tqdm for progress tracking
        for data, labels in tqdm(dataloader, desc="Evaluating", unit="batch"):
            # print('!!')
            data, labels = data.to(device), labels.to(device)
            output = model(data)
            _, preds = torch.max(output.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f_score, _ = precision_recall_fscore_support(all_labels, all_preds, average='micro')
    print(accuracy, precision, recall, f_score)
    return accuracy, precision, recall, f_score

evaluate(model, test_dataset)




