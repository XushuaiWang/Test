import os
import json
import torch
import numpy as np
import logging
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from torch.utils.data import Dataset

from Dataset import load_segment_data, load_UEA_data, uea_archive

logging.basicConfig(format='%(asctime)s | %(levelname)s : %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)


def Setup(args):
    """
        Input:
            args: arguments object from argparse
        Returns:
            config: configuration dictionary
    """
    config = args.__dict__  # configuration dictionary
    # Create output directory
    initial_timestamp = datetime.now()
    run_root = Path(config['output_dir']) / config['data_path']
    run_root.mkdir(parents=True, exist_ok=True)
    output_dir = mkdtemp(prefix=initial_timestamp.strftime("%Y-%m-%d_%H-%M_"), dir=run_root)
    config['output_dir'] = output_dir
    config['save_dir'] = os.path.join(output_dir, 'checkpoints')
    config['pred_dir'] = os.path.join(output_dir, 'predictions')
    config['tensorboard_dir'] = os.path.join(output_dir, 'tb_summaries')
    create_dirs([config['save_dir'], config['pred_dir'], config['tensorboard_dir']])

    # Save configuration as a (pretty) json file
    with open(os.path.join(output_dir, 'configuration.json'), 'w') as fp:
        json.dump(config, fp, indent=4, sort_keys=True)

    logger.info("Stored configuration file in '{}' as a configuration.json".format(output_dir))

    return config


def create_dirs(dirs):
    """
    Input:
        dirs: a list of directories to create, in case these directories are not found
    Returns:
        exit_code: 0 if success, -1 if failure
    """
    try:
        for dir_ in dirs:
            if not os.path.exists(dir_):
                os.makedirs(dir_)
        return 0
    except Exception as err:
        print("Creating directories error: {0}".format(err))
        exit(-1)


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



