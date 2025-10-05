from torch.utils.data import Dataset
import torch
import numpy as np
import random
import os
from dataset.data_augmentation import transform

class PretrainDataset(Dataset):
    def __init__(self, file_path, num_features, patch_size, max_length, norm=None, mask_rate=0.15, append_indices=False):
        """
        :param file_path: path to the folder of the pre-training dataset
        :param num_features: dimension of each pixel
        :param patch_size: patch size
        :param max_length: padded sequence length
        :param norm: mean and std used to normalize the input reflectance
        :param mask_rate: rate of masked timesteps
        :param append_indices: flag to append computed indices to the time series bands
        """
        self.file_path = file_path
        self.max_length = max_length
        self.dimension = num_features
        self.patch_size = patch_size
        self.MASK_TOKEN = np.random.normal(loc=0, scale=1e-2,
                                           size=(num_features, patch_size, patch_size))
        self.mask_rate = mask_rate
        self.append_indices = append_indices

        self.FileList = os.listdir(file_path)
        self.TS_num = len(self.FileList)  # number of unlabeled samples
        self.norm = norm

    def __len__(self):
        return self.TS_num

    def __getitem__(self, item):
        file = self.FileList[item]
        file = os.path.join(self.file_path, file)
        with np.load(file) as sample:
            ts_origin = sample["ts"]  # [seq_Length, band_nums, patch_size, patch_size]
            class_label = sample["class_label"]

            if self.norm is not None:
                m, s = self.norm
                m = np.expand_dims(m, axis=-1)
                s = np.expand_dims(s, axis=-1)
                shape = ts_origin.shape
                ts_origin = ts_origin.reshape((shape[0], shape[1], -1))
                ts_origin = (ts_origin - m) / s
                ts_origin = ts_origin.reshape(shape)
            else:
                ts_origin = ts_origin / 10000.0

            if self.append_indices:
                ts_origin = self.compute_and_append_indices(ts_origin)

            ts_origin = transform(ts_origin)

            # length of the time series (varies for each sample)
            ts_length = ts_origin.shape[0]

            # padding time series to the same length
            ts_origin = np.pad(ts_origin, ((0, self.max_length - ts_length), (0, 0), (0, 0), (0, 0)),
                               mode='constant', constant_values=0.0)

            # acquisition dates of this time series
            doy = sample["doy"]  # [seq_Length, ]
            doy = np.pad(doy, (0, self.max_length - ts_length), mode='constant', constant_values=0)

            # prediction target: the center pixel (the pixel to be classified afterward)
            bert_target = np.squeeze(ts_origin[:, :, 2, 2])  # [max_Length, band_nums]

            # randomly replace some patches with a pre-defined MASK_TOKEN
            ts_masking, mask = self.random_masking(ts_origin, ts_length)

            # mask of valid observations
            bert_mask = np.zeros((self.max_length,), dtype=int)
            bert_mask[:ts_length] = 1
        

        output = {"bert_input": ts_masking,
                  "bert_target": bert_target,
                  "bert_mask": bert_mask,
                  "loss_mask": mask,
                  "timestamp": doy,
                  "class_label": class_label
                  }

        return {key: torch.from_numpy(value) for key, value in output.items()}

    def compute_and_append_indices(self, ts):
        
        """Compute and append the additional indices to the time series for each time step."""
        seq_len, band_nums, patch_size, patch_size = ts.shape

        # Initialize an array to hold the computed indices
        indices = np.zeros((seq_len, 8, patch_size, patch_size))  # 8 indices

        for t in range(seq_len):
            B03 = ts[t, 1, :, :]
            B04 = ts[t, 2, :, :]
            B05 = ts[t, 3, :, :]
            B06 = ts[t, 4, :, :]
            B07 = ts[t, 5, :, :]
            B08 = ts[t, 6, :, :]
            B8A = ts[t, 7, :, :]
            B11 = ts[t, 8, :, :]
            B12 = ts[t, 9, :, :]

            ARI1 = (1 / B03) - (1 / B05)
            NDVI = (B08 - B04) / (B08 + B04)
            n_NDVI = (B8A - B04) / (B8A + B04)
            NDRE = (B08 - B05) / (B08 + B05)
            NDRE2 = (B08 - B06) / (B08 + B06)
            NDRE3 = (B08 - B07) / (B08 + B07)
            NDMI = (B08 - B11) / (B08 + B11)
            NDMI2 = (B08 - B12) / (B08 + B12)

            ARI1 /= 10000.0
            
            indices[t, 0, :, :] = ARI1
            indices[t, 1, :, :] = NDVI
            indices[t, 2, :, :] = n_NDVI
            indices[t, 3, :, :] = NDRE
            indices[t, 4, :, :] = NDRE2
            indices[t, 5, :, :] = NDRE3
            indices[t, 6, :, :] = NDMI
            indices[t, 7, :, :] = NDMI2

        # Concatenate indices to the original bands
        ts = np.concatenate((ts, indices), axis=1)

        return ts

    def random_masking(self, ts, ts_length):
        ts_masking = ts.copy()
        mask = np.zeros((self.max_length,), dtype=int)

        for i in range(ts_length):
            prob = random.random()
            if prob < self.mask_rate:
                mask[i] = 1
                ts_masking[i, :, :, :] = self.MASK_TOKEN

        return ts_masking, mask
