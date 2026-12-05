import csv
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
import torch
from torch.utils.data import Dataset

from Dataset import load_segment_data, load_UEA_data, uea_archive

logging.basicConfig(format='%(asctime)s | %(levelname)s : %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)


def Setup(args):
    config = vars(args).copy()
    archive = Path(config['data_path']).name
    group = 'batch' if config['runs_number'] else config['single_dataset']
    if not group or Path(group).name != group or group == '..':
        raise ValueError(f'Invalid dataset name: {group!r}')
    run_root = Path(config['output_dir']) / archive / group
    run_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    label = re.sub(r'[^\w.-]+', '-', config.get('run_name') or '').strip('._-')[:40]
    prefix = f'{timestamp}_seed-{config["seed"]}_'
    if label:
        prefix += f'{label}_'
    run_dir = Path(mkdtemp(prefix=prefix, dir=run_root))
    config['output_dir'] = str(run_dir)
    write_json(run_dir / 'configuration.json', config)
    logger.info('Experiment directory: %s', run_dir)
    return config


def write_json(path, data):
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary_path = Path(staging) / path.name
        with temporary_path.open('w', encoding='utf-8') as stream:
            json.dump(data, stream, indent=4, sort_keys=True, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
        temporary_path.replace(path)


def write_csv(path, columns, rows):
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary_path = Path(staging) / path.name
        with temporary_path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(path)


def _select_device(requested, gpu):
    if requested == 'cpu' or (requested == 'auto' and gpu < 0):
        return torch.device('cpu')
    if requested in ('auto', 'cuda') and torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        if not 0 <= gpu < device_count:
            raise ValueError(f'--gpu must select a CUDA device from 0 to {device_count - 1}.')
        return torch.device('cuda', gpu)
    if requested in ('auto', 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    if requested == 'auto':
        return torch.device('cpu')
    raise ValueError(f'The requested device ({requested}) is unavailable in this PyTorch environment.')


def Initialization(config):
    device = _select_device(config.get('device', 'auto'), int(config['gpu']))
    threads = config.get('cpu_threads', 0)
    if threads < 0:
        raise ValueError('--cpu_threads must be zero or a positive integer.')
    if threads:
        torch.set_num_threads(threads)
    if config['seed'] is not None:
        torch.manual_seed(config['seed'])
    if device.type == 'cpu' or threads:
        logger.info("PyTorch CPU threads: %d", torch.get_num_threads())
    logger.info("Using device: {}".format(device))
    return device


def Data_Loader(config):
    if Path(config['data_dir']).parent.name == 'Segmentation':
        Data = load_segment_data.load(config)  # Load HAR (WISDM V2) and Ford Datasets
    else:
        Data = load_UEA_data.load(config)  # Load UEA *.ts Data
    return Data


def Data_Verifier(config):
    data_path = Path(config['data_path'])
    dataset = None if config['runs_number'] else config['single_dataset']
    if data_path.name == 'UEA':
        return uea_archive.ensure_datasets(data_path, dataset)

    data_path.mkdir(parents=True, exist_ok=True)
    problems = os.listdir(data_path) if dataset is None else (dataset,)
    return {problem: data_path / problem for problem in problems}


class dataset_class(Dataset):

    def __init__(self, data, label):
        super(dataset_class, self).__init__()

        self.feature = torch.from_numpy(np.require(data, dtype=np.float32, requirements=['C', 'W']))
        self.labels = torch.from_numpy(np.require(label, dtype=np.int64, requirements=['C', 'W']))

    def __getitem__(self, ind):
        return self.feature[ind], self.labels[ind], ind

    def __len__(self):
        return len(self.labels)



