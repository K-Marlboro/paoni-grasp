# Modify from https://www.kaggle.com/paulorzp/run-length-encode-and-decode
import numpy as np


def rle_encode(mask):
    """Encode RLE (Run-length-encode) from 1D binary mask.

    Args:
        mask (np.ndarray): 1D binary mask
    Returns:
        rle (dict): encoded RLE
    """
    length = mask.shape[0]  # # 掩码的长度
    mask = np.concatenate([[0], mask, [0]])  # 在掩码前后添加 0
    runs = np.where(mask[1:] != mask[:-1])[0] + 1  # 找到掩码中值变化的索引
    runs[1::2] -= runs[::2]  # 计算运行长度
    counts = ' '.join(str(x) for x in runs)  # 将运行长度转为字符串
    rle = dict(length=length, counts=counts)  # 构造 RLE 字典
    return rle


def rle_decode(rle):
    """Decode rle to get binary mask.

    Args:
        rle (dict): rle of encoded mask
    Returns:
        mask (np.ndarray): decoded mask
    """
    length = rle['length']
    counts = rle['counts']
    s = counts.split()
    starts, nums = [np.asarray(x, dtype=np.int32) for x in (s[0:][::2], s[1:][::2])]
    starts -= 1
    ends = starts + nums
    mask = np.zeros(length, dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        mask[lo:hi] = 1
    return mask
