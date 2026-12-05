import logging
import math
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

logging.basicConfig(format='%(asctime)s | %(levelname)s : %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)


def save_model(path, epoch, model, optimizer=None, *, key_metric=None, validation_metrics=None):
    if isinstance(model, torch.nn.DataParallel):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    data = {'epoch': epoch,
            'state_dict': state_dict}
    if not (optimizer is None):
        data['optimizer'] = optimizer.state_dict()
    if key_metric is not None:
        data.update(key_metric=key_metric, validation_metrics=validation_metrics)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary_path = Path(staging) / path.name
        torch.save(data, temporary_path)
        temporary_path.replace(path)


class SaveBestModel:
    """Keep the earliest checkpoint with the best validation score."""

    def __init__(self, key_metric):
        if key_metric not in ('accuracy', 'loss'):
            raise ValueError(f'Unsupported checkpoint metric: {key_metric}')
        self.key_metric = key_metric
        self.best_score = None
        self.best_epoch = None
        self.best_validation = None

    def __call__(self, metrics, epoch, model, optimizer, path):
        loss = float(metrics['loss'])
        accuracy = float(metrics['accuracy'])
        score = (accuracy, -loss) if self.key_metric == 'accuracy' else (-loss,)
        if not all(math.isfinite(value) for value in score):
            logger.warning('Skipping non-finite validation score at epoch %d', epoch)
            return
        if self.best_score is not None and score <= self.best_score:
            return

        validation = {'accuracy': accuracy, 'loss': loss}
        save_model(path, epoch, model, optimizer, key_metric=self.key_metric, validation_metrics=validation)
        self.best_score = score
        self.best_epoch = epoch
        self.best_validation = validation
        logger.info('Saved best checkpoint at epoch %d (%s=%g)', epoch, self.key_metric, validation[self.key_metric])


def load_model(model, model_path, optimizer=None, resume=False, change_output=False,
               lr=None, lr_step=None, lr_factor=None):
    start_epoch = 0
    checkpoint = torch.load(model_path, map_location=lambda storage, loc: storage)
    state_dict = deepcopy(checkpoint['state_dict'])
    if change_output:
        for key, val in checkpoint['state_dict'].items():
            if key.startswith('output_layer'):
                state_dict.pop(key)
    model.load_state_dict(state_dict, strict=False)
    print('Loaded model from {}. Epoch: {}'.format(model_path, checkpoint['epoch']))

    # resume optimizer parameters
    if optimizer is not None and resume:
        if 'optimizer' in checkpoint:
            saved_optimizer = checkpoint['optimizer']
            new_params = {
                param for name, param in model.named_parameters()
                if name.startswith('scale_encoders.')
                and name.endswith('.FeedForward.1.conv.weight')
                and name not in state_dict
            }
            if 'cross_scale.attention.in_proj_weight' in state_dict and 'cross_scale.alpha' not in state_dict:
                new_params.add(model.cross_scale.alpha)
            new_params.update(
                param for name, param in model.named_parameters()
                if (name.startswith('token_pool.') or '.pap.' in name) and name not in state_dict
            )
            if new_params:
                # Start new parameters without optimizer history and preserve the saved states by position.
                groups = saved_optimizer['param_groups']
                fresh_id = max((i for group in groups for i in group['params']), default=-1) + 1
                for saved, current in zip(groups, optimizer.param_groups):
                    positions = [index for index, param in enumerate(current['params']) if param in new_params]
                    if len(current['params']) == len(saved['params']) + len(positions):
                        for index in positions:
                            saved['params'].insert(index, fresh_id)
                            fresh_id += 1
            optimizer.load_state_dict(saved_optimizer)
            start_epoch = checkpoint['epoch']
            start_lr = lr
            for i in range(len(lr_step)):
                if start_epoch >= lr_step[i]:
                    start_lr *= lr_factor[i]
            for param_group in optimizer.param_groups:
                param_group['lr'] = start_lr
            print('Resumed optimizer with start lr', start_lr)
        else:
            print('No optimizer parameters in checkpoint.')
    if optimizer is not None:
        return model, optimizer, start_epoch
    else:
        return model


def readable_time(time_difference):
    """Convert a float measuring time difference in seconds into a tuple of (hours, minutes, seconds)"""

    hours = time_difference // 3600
    minutes = (time_difference // 60) % 60
    seconds = time_difference % 60

    return hours, minutes, seconds
