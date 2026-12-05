import csv
import logging
import torch
import numpy as np
from collections import OrderedDict
from pathlib import Path
import time
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from Models.loss import l2_reg_loss
from Models import utils, analysis

logger = logging.getLogger('__main__')

class BaseTrainer(object):

    def __init__(self, model, dataloader, device, loss_module, optimizer=None, l2_reg=None,
                 print_conf_mat=False):

        self.model = model
        self.dataloader = dataloader
        self.device = torch.device(device)
        # CUDA loaders use pinned memory. Keep MPS uploads blocking for pageable batches.
        self.non_blocking = self.device.type == 'cuda'
        self.optimizer = optimizer
        self.loss_module = loss_module
        self.l2_reg = l2_reg
        self.print_conf_mat = print_conf_mat
        self.epoch_metrics = OrderedDict()

    def train_epoch(self, epoch_num=None):
        raise NotImplementedError('Please override in child class')

    def evaluate(self, epoch_num=None, keep_all=True):
        raise NotImplementedError('Please override in child class')

class SupervisedTrainer(BaseTrainer):

    def __init__(self, *args, **kwargs):

        super(SupervisedTrainer, self).__init__(*args, **kwargs)

        if isinstance(args[3], torch.nn.CrossEntropyLoss):
            # self.classification = True  # True if classification, False if regression
            self.analyzer = analysis.Analyzer(print_conf_mat=False)
        else:
            self.classification = False
        if kwargs['print_conf_mat']:
            self.analyzer = analysis.Analyzer(print_conf_mat=True)
        #self.archive_name = kwargs.get("archive_name", None)



    def train_epoch(self, epoch_num=None):

        self.model = self.model.train()

        batch_losses = []
        total_samples = 0  # total samples in epoch

        for X, targets, _ in self.dataloader:
            targets = targets.to(self.device, non_blocking=self.non_blocking)
            predictions = self.model(X.to(self.device, non_blocking=self.non_blocking))

            loss = self.loss_module(predictions, targets)  # (batch_size,) loss for each sample in the batch
            batch_loss = torch.sum(loss)
            mean_loss = batch_loss / len(loss)  # mean loss (over samples) used for optimization

            if self.l2_reg:
                total_loss = mean_loss + self.l2_reg * l2_reg_loss(self.model)
            else:
                total_loss = mean_loss

            # Zero gradients, perform a backward pass, and update the weights.
            self.optimizer.zero_grad()
            total_loss.backward()

            # torch.nn.utils.clip_grad_value_(self.model.parameters(), clip_value=1.0)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=4.0)
            self.optimizer.step()

            total_samples += len(loss)
            batch_losses.append(batch_loss.detach())

        # Transfer the scalar batch sums together and retain the host-side loss reduction.
        epoch_loss = sum(torch.stack(batch_losses).cpu().tolist()) / total_samples
        self.epoch_metrics['epoch'] = epoch_num
        self.epoch_metrics['loss'] = epoch_loss
        return self.epoch_metrics

    @torch.no_grad()
    def evaluate(self, epoch_num=None, keep_all=True):

        self.model = self.model.eval()

        batch_losses = []
        batch_predictions = []
        batch_targets = []
        batch_indices = []
        total_samples = 0
        for X, targets, indices in self.dataloader:
            batch_targets.append(targets)
            if keep_all:
                batch_indices.append(indices)
            targets = targets.to(self.device, non_blocking=self.non_blocking)
            predictions = self.model(X.to(self.device, non_blocking=self.non_blocking))
            loss = self.loss_module(predictions, targets)  # (batch_size,) loss for each sample in the batch
            batch_losses.append(loss.sum())
            batch_predictions.append(predictions)
            total_samples += len(loss)

        epoch_loss = sum(torch.stack(batch_losses).cpu().tolist()) / total_samples
        self.epoch_metrics['epoch'] = epoch_num
        self.epoch_metrics['loss'] = epoch_loss

        logits = torch.cat(batch_predictions, dim=0).cpu()
        probabilities = logits.softmax(dim=1)
        confidence, predicted_labels = probabilities.max(dim=1)
        predictions = predicted_labels.numpy()
        targets = torch.cat(batch_targets, dim=0).reshape(-1).cpu().numpy()
        class_names = np.arange(logits.size(1))

        metrics_dict = self.analyzer.analyze_classification(predictions, targets, class_names)

        self.epoch_metrics['accuracy'] = metrics_dict['total_accuracy']  # same as average recall over all classes
        self.epoch_metrics['precision'] = metrics_dict['prec_avg']  # average precision over all classes

        if keep_all:
            sample_indices = torch.cat(batch_indices).tolist()
            metrics_dict['predictions'] = [
                {'sample_index': index, 'target': target, 'prediction': prediction, 'confidence': score}
                for index, target, prediction, score in zip(
                    sample_indices, targets.tolist(), predictions.tolist(), confidence.tolist(),
                )
            ]

        return self.epoch_metrics, metrics_dict


def validate(val_evaluator, tensorboard_writer, epoch):
    """Evaluate the validation set and log its metrics."""
    with torch.no_grad():
        aggr_metrics, _ = val_evaluator.evaluate(epoch, keep_all=False)
    print_str = 'Validation Summary: '
    for k, v in aggr_metrics.items():
        tensorboard_writer.add_scalar('{}/val'.format(k), v, epoch)
        print_str += '{}: {:8f} | '.format(k, v)
    logger.info(print_str)

    return aggr_metrics


def train_runner(config, model, trainer, val_evaluator, path, *, results_dir=None):
    epochs = config['epochs']
    optimizer = config['optimizer']
    total_start_time = time.monotonic()
    results_dir = Path(results_dir) if results_dir is not None else Path(path).parent
    results_dir.mkdir(parents=True, exist_ok=True)
    save_best_model = utils.SaveBestModel(config['key_metric'])
    history_path = results_dir / 'history.csv'
    with history_path.open('w', encoding='utf-8', newline='') as stream, SummaryWriter(
        log_dir=str(results_dir / 'tensorboard')
    ) as tensorboard_writer:
        history = csv.writer(stream)
        history.writerow(('epoch', 'train_loss', 'val_loss', 'val_accuracy', 'val_precision'))
        stream.flush()
        for epoch in tqdm(range(1, epochs + 1), desc='Training Epoch', leave=False):
            aggr_metrics_train = trainer.train_epoch(epoch)
            aggr_metrics_val = validate(val_evaluator, tensorboard_writer, epoch)
            history.writerow((epoch, aggr_metrics_train['loss'], aggr_metrics_val['loss'],
                              aggr_metrics_val['accuracy'], aggr_metrics_val['precision']))
            stream.flush()
            save_best_model(aggr_metrics_val, epoch, model, optimizer, path)

            print_str = 'Epoch {} Training Summary: '.format(epoch)
            for k, v in aggr_metrics_train.items():
                tensorboard_writer.add_scalar('{}/train'.format(k), v, epoch)
                print_str += '{}: {:8f} | '.format(k, v)
            logger.info(print_str)

    total_runtime = time.monotonic() - total_start_time
    logger.info("Train Time: {} hours, {} minutes, {} seconds\n".format(*utils.readable_time(total_runtime)))
    if save_best_model.best_score is None:
        raise RuntimeError(f'No valid validation checkpoint was saved for {path}')
    return save_best_model.best_epoch, save_best_model.best_validation, total_runtime
