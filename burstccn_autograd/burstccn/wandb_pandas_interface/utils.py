import math


def compute_batches_per_epoch(dataset, use_validation, batch_size):
    assert dataset in ['mnist', 'cifar10']

    if use_validation:
        dataset_size = 50000
    else:
        dataset_size = 60000

    return math.ceil(dataset_size / batch_size)