import numpy as np
import os
from os.path import join as pjoin
from tqdm import tqdm


def statistics_from_valid_rows(rows, lengths, train_ids, joints_num=22):
    """Compute the repository's grouped HumanML3D moments on valid training frames."""
    selected = []
    for row_id in train_ids:
        data = np.asarray(rows[row_id])
        length = int(lengths[row_id])
        if data.ndim != 2 or length <= 0 or length > len(data):
            raise ValueError("each training row needs a valid positive frame length")
        channel_count = (4 + (joints_num - 1) * 3) if joints_num else data.shape[-1]
        data = data[:length, :channel_count]
        if not np.isfinite(data).all():
            raise ValueError("valid training frames must be finite")
        selected.append(data)
    if not selected:
        raise ValueError("at least one training row is required")
    data = np.concatenate(selected, axis=0)
    mean = data.mean(axis=0)
    std = data.std(axis=0)
    if joints_num:
        std[0:1] = std[0:1].mean()
        std[1:3] = std[1:3].mean()
        std[3:4] = std[3:4].mean()
        std[4:4 + (joints_num - 1) * 3] = std[4:4 + (joints_num - 1) * 3].mean()
    return mean, std

#################################################################################
#                                Calculate Mean Std                             #
#################################################################################
def mean_variance(data_dir, save_dir, joints_num):
    file_list = os.listdir(data_dir)
    data_list = []

    for file in tqdm(file_list):
        data = np.load(pjoin(data_dir, file))
        if np.isnan(data).any():
            print(file)
            continue
        data_list.append(data[:, :4+(joints_num-1)*3])

    data = np.concatenate(data_list, axis=0)
    print(data.shape)
    Mean = data.mean(axis=0)
    Std = data.std(axis=0)
    Std[0:1] = Std[0:1].mean() / 1.0
    Std[1:3] = Std[1:3].mean() / 1.0
    Std[3:4] = Std[3:4].mean() / 1.0
    Std[4: 4+(joints_num - 1) * 3] = Std[4: 4+(joints_num - 1) * 3].mean() / 1.0

    np.save(pjoin(save_dir, 'Mean.npy'), Mean)
    np.save(pjoin(save_dir, 'Std.npy'), Std)

    return Mean, Std


if __name__ == '__main__':
    data_dir1 = 'datasets/HumanML3D/new_joint_vecs/'
    save_dir1 = 'datasets/HumanML3D/'
    mean, std = mean_variance(data_dir1, save_dir1, 22)

    data_dir2 = 'datasets/KIT-ML/new_joint_vecs/'
    save_dir2 = 'datasets/KIT-ML/'
    mean2, std2 = mean_variance(data_dir2, save_dir2, 21)
