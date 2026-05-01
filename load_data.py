import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from scipy import signal

def min_max_normalize(x):
    x_min = np.min(x)
    x_max = np.max(x)
    if x_max - x_min == 0:
        return np.zeros_like(x)
    return (x - x_min) / (x_max - x_min)


def get_data(data_path, label_path, batch_size, task, resample, resample_num, shuffle = True, float_prec = 32, normalize = 'minmax', label_map=None):
    data = np.load(data_path)
    label = np.load(label_path)
    # Remap classification labels to 0..K-1 (handles 1-indexed or non-contiguous labels)
    if task == 'classification' and label_map is not None:
        label = np.array([label_map[int(v)] for v in label], dtype=np.int64)
    nan_count = np.isnan(data).sum()
    if nan_count > 0:
        print(f'WARNING: {data_path} contains {nan_count} NaN values, replacing with 0')
        data = np.nan_to_num(data, nan=0.0)
    nan_label = np.isnan(label).sum() if label.dtype.kind == 'f' else 0
    if nan_label > 0:
        print(f'WARNING: {label_path} contains {nan_label} NaN labels, replacing with 0')
        label = np.nan_to_num(label, nan=0.0)
    if resample:
        data_new = []
        for i in range(len(data)):
            data_new.append(signal.resample(data[i], resample_num))

        data = np.array(data_new)

    print(data.shape)

    # data = data[:1000]
    # label = label[:1000]
    # data = data[:, ::2]
    # # print(data.shape)
    # data = data[:, :1000]

    if len(data.shape) == 2:

        data = data.reshape((data.shape[0], 1, data.shape[1]))

    if normalize == 'minmax':
        for i in range(data.shape[1]):
            for j in range(data.shape[0]):
                data[j][i] = min_max_normalize(data[j][i])
    elif normalize == 'none':
        pass
    else:
        raise ValueError(f"Unknown normalize='{normalize}' (expected 'minmax' or 'none')")

    data = torch.tensor(data, dtype=torch.float32)
    if task == 'classification':
        label = torch.tensor(label, dtype=torch.long)
    else:
        if float_prec == 32:
            label = torch.tensor(label, dtype=torch.float32)
        elif float_prec == 16:
            label = torch.tensor(label, dtype=torch.float16)
        elif float_prec == 64:
            label = torch.tensor(label, dtype=torch.float64)

    dataset = TensorDataset(data, label)
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle) 
    return dataloader


# print(np.load('/mnt/beegfs/home/ywu60/dataset/stanford_dataset/X_train.npy').shape)
# print(np.load('/mnt/beegfs/home/ywu60/dataset/stanford_dataset/X_val.npy').shape)
# print(np.load('/mnt/beegfs/home/ywu60/dataset/stanford_dataset/X_test.npy').shape)