import numpy as np
import logging
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from sklearn import model_selection
from sklearn.preprocessing import StandardScaler, LabelEncoder
#from sktime.utils.load_data import load_from_tsfile_to_dataframe
from sktime.datasets import load_from_tsfile_to_dataframe

from Dataset import uea_archive

logger = logging.getLogger(__name__)
_CACHE_VERSION = 1


def load(config):
    validation_ratio = config['val_ratio']
    if not 0 < validation_ratio < 1:
        raise ValueError('UEA training requires --val_ratio between 0 and 1 (exclusive).')

    settings = {
        'version': _CACHE_VERSION,
        'Norm': config['Norm'],
        'val_ratio': validation_ratio,
    }
    data_dir = Path(config['data_dir'])
    dataset = data_dir.name
    cache_file = data_dir / f'{dataset}.npy'
    data = _load_cache(cache_file, settings)
    if data is None:
        train_name, test_name = f'{dataset}_TRAIN.ts', f'{dataset}_TEST.ts'
        if not all((data_dir / name).is_file() for name in (train_name, test_name)):
            if not config.get('data_path') or dataset not in uea_archive.UEA_DATASETS:
                raise FileNotFoundError(
                    f'Cannot build a matching UEA cache for {dataset}. '
                    f'Place {train_name} and {test_name} in {data_dir}.'
                )
            source_dir = uea_archive.ensure_datasets(
                Path(config['data_path']), dataset, require_sources=True,
            )[dataset]
            if source_dir != data_dir:
                data_dir = source_dir
                cache_file = data_dir / cache_file.name
                data = _load_cache(cache_file, settings)

        if data is None:
            logger.info('Loading and preprocessing data from %s', data_dir)
            data = _preprocess(data_dir / train_name, data_dir / test_name, settings)
            with TemporaryDirectory(dir=data_dir) as temp_dir:
                staged_cache = Path(temp_dir) / cache_file.name
                np.save(staged_cache, dict(data, _cache_settings=settings), allow_pickle=True)
                staged_cache.replace(cache_file)

    for split in ('train', 'val', 'test'):
        logger.info('%d samples in the %s split', len(data[f'{split}_label']), split)
    return data


def _load_cache(cache_file, settings):
    if not cache_file.is_file():
        return None
    data = np.load(cache_file, allow_pickle=True).item()
    if data.pop('_cache_settings', None) != settings:
        logger.info('Preprocessing settings unavailable or different for %s', cache_file)
        return None
    logger.info('Loading preprocessed data from %s', cache_file)
    return data


def _preprocess(train_file, test_file, settings):
    train_df, y_train = load_from_tsfile_to_dataframe(str(train_file))
    test_df, y_test = load_from_tsfile_to_dataframe(str(test_file))

    y_train = LabelEncoder().fit_transform(y_train)
    y_test = LabelEncoder().fit_transform(y_test)

    train_lengths = train_df.apply(lambda channel: channel.map(len)).to_numpy()
    test_lengths = test_df.apply(lambda channel: channel.map(len)).to_numpy()
    train_max_seq_len = int(np.max(train_lengths[:, 0]))
    test_max_seq_len = int(np.max(test_lengths[:, 0]))
    max_seq_len = np.max([train_max_seq_len, test_max_seq_len])

    X_train = process_ts_data(train_df, max_seq_len, normalise=False)
    X_test = process_ts_data(test_df, max_seq_len, normalise=False)

    if settings['Norm']:
        mean, std = mean_std(X_train)
        mean = np.repeat(mean, max_seq_len).reshape(X_train.shape[1], max_seq_len)
        std = np.repeat(std, max_seq_len).reshape(X_train.shape[1], max_seq_len)
        X_train = mean_std_transform(X_train, mean, std)
        X_test = mean_std_transform(X_test, mean, std)

    train_data, train_label, val_data, val_label = split_dataset(
        X_train, y_train, settings['val_ratio'],
    )
    return {
        'max_len': max_seq_len,
        'All_train_data': X_train,
        'All_train_label': y_train,
        'train_data': train_data,
        'train_label': train_label,
        'val_data': val_data,
        'val_label': val_label,
        'test_data': X_test,
        'test_label': y_test,
    }


def split_dataset(data, label, validation_ratio):
    splitter = model_selection.StratifiedShuffleSplit(n_splits=1, test_size=validation_ratio, random_state=1234)
    train_indices, val_indices = zip(*splitter.split(X=np.zeros(len(label)), y=label))
    train_data = data[train_indices]
    train_label = label[train_indices]
    val_data = data[val_indices]
    val_label = label[val_indices]
    return train_data, train_label, val_data, val_label


def fill_missing(x: np.array, max_len: int, vary_len: str = "suffix-noise", normalise: bool = True):
    if vary_len == "zero":
        if normalise:
            x = StandardScaler().fit_transform(x)
        x = np.nan_to_num(x)
    elif vary_len == 'prefix-suffix-noise':
        for i in range(len(x)):
            series = list()
            for a in x[i, :]:
                if np.isnan(a):
                    break
                series.append(a)
            series = np.array(series)
            seq_len = len(series)
            diff_len = int(0.5 * (max_len - seq_len))

            for j in range(diff_len):
                x[i, j] = random.random() / 1000

            for j in range(diff_len, seq_len):
                x[i, j] = series[j - seq_len]

            for j in range(seq_len, max_len):
                x[i, j] = random.random() / 1000

            if normalise:
                tmp = StandardScaler().fit_transform(x[i].reshape(-1, 1))
                x[i] = tmp[:, 0]
    elif vary_len == 'uniform-scaling':
        for i in range(len(x)):
            series = list()
            for a in x[i, :]:
                if np.isnan(a):
                    break
                series.append(a)
            series = np.array(series)
            seq_len = len(series)

            for j in range(max_len):
                scaling_factor = int(j * seq_len / max_len)
                x[i, j] = series[scaling_factor]
            if normalise:
                tmp = StandardScaler().fit_transform(x[i].reshape(-1, 1))
                x[i] = tmp[:, 0]
    else:
        for i in range(len(x)):
            for j in range(len(x[i])):
                if np.isnan(x[i, j]):
                    x[i, j] = random.random() / 1000

            if normalise:
                tmp = StandardScaler().fit_transform(x[i].reshape(-1, 1))
                x[i] = tmp[:, 0]

    return x


def process_ts_data(x, max_len, vary_len: str = "suffix-noise", normalise: bool = False):
    """
    This is a function to process the data, i.e. convert dataframe to numpy array
    :param X:
    :param normalise:
    :return:
    """
    num_instances, num_dim = x.shape
    columns = x.columns
    # max_len = np.max([len(X[columns[0]][i]) for i in range(num_instances)])
    output = np.zeros((num_instances, num_dim, max_len), dtype=np.float64)
    for i in range(num_dim):
        for j in range(num_instances):
            lengths = len(x[columns[i]][j].values)
            end = min(lengths, max_len)
            output[j, i, :end] = x[columns[i]][j].values
        output[:, i, :] = fill_missing(output[:, i, :], max_len, vary_len, normalise)
    return output


def mean_std(train_data):
    m_len = np.mean(train_data, axis=2)
    mean = np.mean(m_len, axis=0)

    s_len = np.std(train_data, axis=2)
    std = np.max(s_len, axis=0)

    return mean, std


def mean_std_transform(train_data, mean, std):
    return (train_data - mean) / std
