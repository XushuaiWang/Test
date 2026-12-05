import argparse
import logging
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
from torch.utils.data import DataLoader
from art import text2art
# Import Project Modules -----------------------------------------------------------------------------------------------
from utils import Setup, Initialization, Data_Loader, dataset_class, Data_Verifier, write_csv, write_json
from Models.model import model_factory, count_parameters
from Models.optimizers import get_optimizer
from Models.loss import get_loss_module
from Models.utils import load_model
from Training import SupervisedTrainer, train_runner

logger = logging.getLogger('__main__')


def parse_bool(value):
    value = value.lower()
    if value not in ('true', 'false'):
        raise argparse.ArgumentTypeError('expected True or False')
    return value == 'true'


parser = argparse.ArgumentParser(description='Train and evaluate PatchMTSC.')
data = parser.add_argument_group('Data and output')
data.add_argument('--data_path', default='Dataset/UEA/', choices=('Dataset/UEA/', 'Dataset/Segmentation/'),
                  help='Dataset archive')
data.add_argument('--single_dataset', default='ERing', help='Dataset to train in single-dataset mode')
data.add_argument('--runs_number', type=parse_bool, nargs='?', const=True, default=False,
                  help='Run all datasets (True or False)')
data.add_argument('--Norm', type=parse_bool, default=False, help='Normalize UEA data (True or False)')
data.add_argument('--val_ratio', type=float, default=0.2, help='Validation fraction when preprocessing UEA data')
data.add_argument('--output_dir', default='Results', help='Root directory for checkpoints and results')
data.add_argument('--run_name', help='Optional experiment label included in the run directory name')

model_args = parser.add_argument_group('Model')
model_args.add_argument('--temporal_cnn', choices=('multiscale_3', 'multiscale', 'single'), default='multiscale_3',
                        help='Choose the 3-branch, 4-branch, or original single temporal convolution')
model_args.add_argument('--variable_fusion', choices=('dynamic', 'none'), default='dynamic',
                        help='Mix original variables with sample-specific attention before spatial convolution')
model_args.add_argument('--Net_Type', default='C-T', choices=('T', 'C-T'),
                        help='Model architecture')
model_args.add_argument('--emb_size', type=int, default=64, help='Embedding width')
model_args.add_argument('--d_model_patch', type=int, default=16, help='Patch token embedding width')
model_args.add_argument('--dim_ff', type=int, default=128, help='Transformer feed-forward width')
model_args.add_argument('--ffn_kernel_size', type=int, default=7,
                        help='Conv-FFN temporal kernel size (positive integer)')
model_args.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
model_args.add_argument('--patch_len', type=int, nargs='+', default=[8,16],
                        help='Patch lengths. Give one length to run a single scale.')
model_args.add_argument('--stride', type=int, nargs='+',
                        help='One stride for all scales or one per patch length. Defaults to half each patch length.')
model_args.add_argument('--padding_patch', default='end', help='Patch padding mode (end or None)')
model_args.add_argument('--Fix_pos_encode', choices=('tAPE', 'Learn', 'None'), default='tAPE',
                        help='Absolute positional encoding')
model_args.add_argument('--Rel_pos_encode', choices=('eRPE', 'Vector', 'None'), default='eRPE',
                        help='Relative positional encoding')
model_args.add_argument('--patch_interaction', choices=('cross_attention', 'independent'), default='cross_attention',
                        help='Exchange tokens across patch scales or encode each scale independently')
model_args.add_argument('--patch_fusion', choices=('learned_weighted', 'token_dynamic', 'pooled'),
                        default='learned_weighted',
                        help='Use learned scale weights, token-dependent weights, or pooled scale weighting')
model_args.add_argument('--mpnn_mode', choices=('per_scale_single', 'per_scale', 'shared', 'unified'),
                        default='per_scale_single',
                        help='Use one MPNN per scale or select how to arrange a pair of MPNNs')
model_args.add_argument('--mpnn_graph', choices=('global', 'local_global', 'distance'), default='global',
                        help='Use the sparse global graph, fuse it with the local graph, or use the distance graph')
model_args.add_argument('--mpnn_global_topk', type=int, default=3,
                        help='Maximum global neighbors per node. Use 0 for the dense global graph.')
model_args.add_argument('--weight_decay', type=float, default=0.0, help='Graph distance decay setting')
model_args.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout for positional encoding, cross-scale attention, and feed-forward layers')
model_args.add_argument('--pap_dropout', type=float, default=0.0, help='Residual attention pooling dropout')

training = parser.add_argument_group('Training')
training.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
training.add_argument('--batch_size', type=int, default=16, help='Batch size')
training.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
training.add_argument('--key_metric', choices=('accuracy', 'loss'), default='accuracy',
                      help='Validation metric used to select the best checkpoint')
training.add_argument('--seed', default=1234, type=int, help='PyTorch random seed')

runtime = parser.add_argument_group('Runtime')
runtime.add_argument('--device', choices=('auto', 'cuda', 'mps', 'cpu'), default='auto',
                     help='Training device. Auto selects CUDA, then Apple MPS, then CPU')
runtime.add_argument('--gpu', type=int, default=0, help='CUDA device index, or -1 to force CPU in auto mode')
runtime.add_argument('--cpu_threads', type=int, default=0,
                     help='PyTorch CPU threads. Use 0 to keep the PyTorch default')


SUMMARY_COLUMNS = (
    'dataset', 'seed', 'best_epoch', 'key_metric', 'val_accuracy', 'val_loss',
    'test_accuracy', 'test_loss', 'test_precision', 'train_seconds', 'checkpoint',
)


def run_dataset(dataset, data_dir, results_dir, config, device):
    config = dict(config, data_dir=str(data_dir))
    results_dir.mkdir(parents=True, exist_ok=True)
    print(text2art(dataset, font='small'))
    logger.info('Loading data for %s', dataset)
    data = Data_Loader(config)
    loaders = {
        split: DataLoader(
            dataset_class(data[f'{split}_data'], data[f'{split}_label']),
            batch_size=config['batch_size'], shuffle=True, pin_memory=device.type == 'cuda',
        )
        for split in ('train', 'val', 'test')
    }

    config['Data_shape'] = data['train_data'].shape
    config['num_labels'] = int(max(data['train_label'])) + 1
    model = model_factory(config).to(device)
    parameter_count = count_parameters(model)
    logger.info('Model:\n%s', model)
    logger.info('Total number of parameters: %d', parameter_count)
    optim_class = get_optimizer('RAdam')
    optimizer = optim_class(model.parameters(), lr=config['lr'], weight_decay=0)
    config['optimizer'] = optimizer
    loss_module = get_loss_module()
    checkpoint = results_dir / 'checkpoints' / 'model_best.pth'

    trainer = SupervisedTrainer(model, loaders['train'], device, loss_module, optimizer,
                                l2_reg=0, print_conf_mat=False)
    val_evaluator = SupervisedTrainer(model, loaders['val'], device, loss_module, print_conf_mat=False)
    logger.info('Starting training')
    best_epoch, validation, train_seconds = train_runner(
        config, model, trainer, val_evaluator, checkpoint, results_dir=results_dir,
    )
    model, _, _ = load_model(model, checkpoint, optimizer)
    evaluator = SupervisedTrainer(model, loaders['test'], device, loss_module, print_conf_mat=True)
    test, details = evaluator.evaluate(keep_all=True)
    logger.info('Best Model Test Summary: loss=%.6f, accuracy=%.6f, precision=%.6f',
                test['loss'], test['accuracy'], test['precision'])

    summary_row = {
        'dataset': dataset,
        'seed': config['seed'],
        'best_epoch': best_epoch,
        'key_metric': config['key_metric'],
        'val_accuracy': validation['accuracy'],
        'val_loss': validation['loss'],
        'test_accuracy': float(test['accuracy']),
        'test_loss': float(test['loss']),
        'test_precision': float(test['precision']),
        'train_seconds': train_seconds,
        'checkpoint': checkpoint.relative_to(config['output_dir']).as_posix(),
    }
    write_csv(
        results_dir / 'predictions.csv', ('sample_index', 'target', 'prediction', 'confidence'),
        sorted(details['predictions'], key=lambda row: row['sample_index']),
    )
    write_json(results_dir / 'metrics.json', {
        **summary_row,
        'data_dir': config['data_dir'],
        'data_shape': config['Data_shape'],
        'num_labels': config['num_labels'],
        'parameter_count': parameter_count,
        'samples': {split: len(loader.dataset) for split, loader in loaders.items()},
        'device': str(device),
    })
    return summary_row


def run_experiment(config, device):
    run_dir = Path(config['output_dir'])
    summary_path = run_dir / 'summary.csv'
    summary_rows = []
    write_csv(summary_path, SUMMARY_COLUMNS, summary_rows)
    for dataset, data_dir in Data_Verifier(config).items():
        results_dir = run_dir / 'datasets' / dataset if config['runs_number'] else run_dir
        summary_rows.append(run_dataset(dataset, data_dir, results_dir, config, device))
        write_csv(summary_path, SUMMARY_COLUMNS, summary_rows)
    logger.info('Experiment summary saved to %s', summary_path)


if __name__ == '__main__':
    args = parser.parse_args()
    if args.ffn_kernel_size < 1:
        parser.error('--ffn_kernel_size must be a positive integer')
    if args.mpnn_global_topk < 0:
        parser.error('--mpnn_global_topk must be nonnegative')
    try:
        device = Initialization(vars(args))
        config = Setup(args)
    except ValueError as error:
        parser.error(str(error))
    run_experiment(config, device)
