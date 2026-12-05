import os
import argparse
import logging
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from art import *
# Import Project Modules -----------------------------------------------------------------------------------------------
from utils import Setup, Initialization, Data_Loader, dataset_class, Data_Verifier
from Models.model import model_factory, count_parameters
from Models.optimizers import get_optimizer
from Models.loss import get_loss_module
from Models.utils import load_model
from Training import SupervisedTrainer, train_runner

logger = logging.getLogger('__main__')


def parse_normalization(value):
    value = value.lower()
    if value not in ('true', 'false'):
        raise argparse.ArgumentTypeError('expected True or False')
    return value == 'true'


parser = argparse.ArgumentParser(description='Train and evaluate PatchMTSC.')
data = parser.add_argument_group('Data and output')
data.add_argument('--data_path', default='Dataset/UEA/', choices=('Dataset/UEA/', 'Dataset/Segmentation/'),
                  help='Dataset archive')
data.add_argument('--single_dataset', default='JapaneseVowels', help='Dataset to train in single-dataset mode')
data.add_argument('--runs_number', type=bool, default=False, help='Pass True to run all datasets')
data.add_argument('--Norm', type=parse_normalization, default=False, help='Normalize UEA data (True or False)')
data.add_argument('--val_ratio', type=float, default=0.2, help='Validation fraction when preprocessing UEA data')
data.add_argument('--output_dir', default='Results', help='Root directory for checkpoints and results')

model_args = parser.add_argument_group('Model')
model_args.add_argument('--temporal_cnn', choices=('multiscale_3', 'multiscale', 'single'), default='multiscale_3',
                        help='Choose the 3-branch, 4-branch, or original single temporal convolution')
model_args.add_argument('--variable_fusion', choices=('dynamic', 'none'), default='dynamic',
                        help='Mix original variables with sample-specific attention before spatial convolution')
model_args.add_argument('--Net_Type', default=['C-T'], choices=('T', 'C-T'),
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
model_args.add_argument('--mpnn_graph', choices=('local_global', 'distance'), default='local_global',
                        help='Fuse local and global neighbors or use the original distance graph in single MPNNs')
model_args.add_argument('--weight_decay', type=float, default=1, help='Graph distance decay setting')
model_args.add_argument('--dropout', type=float, default=0.5, help='Attention and feed-forward dropout')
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


if __name__ == '__main__':
    args = parser.parse_args()
    if args.ffn_kernel_size < 1:
        parser.error('--ffn_kernel_size must be a positive integer')
    try:
        device = Initialization(vars(args))
    except ValueError as error:
        parser.error(str(error))
    config = Setup(args)
    pin_memory = device.type == 'cuda'
    dataset_paths = Data_Verifier(config)
    All_Results = ['Datasets', 'PatchMTSC']  # Use to store the accuracy of PatchMTSC in e.g "Result/Datasets/UEA"

    if config['runs_number']:
        for problem, data_dir in dataset_paths.items():
            config['data_dir'] = str(data_dir)
            print(text2art(problem, font='small'))  # font='small'
            print("Now run the dataset:", problem)
            # print("output dir:", os.path.join(config['pred_dir'] + '/' + problem + '.csv'))
            # ------------------------------------ Load Data ---------------------------------------------------------------
            logger.info("Loading Data ...")
            Data = Data_Loader(config)
            train_dataset = dataset_class(Data['train_data'], Data['train_label'])
            val_dataset = dataset_class(Data['val_data'], Data['val_label'])
            test_dataset = dataset_class(Data['test_data'], Data['test_label'])

            train_loader = DataLoader(dataset=train_dataset, batch_size=config['batch_size'], shuffle=True,
                                      pin_memory=pin_memory)
            val_loader = DataLoader(dataset=val_dataset, batch_size=config['batch_size'], shuffle=True,
                                    pin_memory=pin_memory)
            test_loader = DataLoader(dataset=test_dataset, batch_size=config['batch_size'], shuffle=True,
                                     pin_memory=pin_memory)
            # --------------------------------------------------------------------------------------------------------------
            # -------------------------------------------- Build Model -----------------------------------------------------
            dic_position_results = [problem]

            logger.info("Creating model ...")
            config['Data_shape'] = Data['train_data'].shape
            config['num_labels'] = int(max(Data['train_label'])) + 1
            model = model_factory(config)
            logger.info("Model:\n{}".format(model))
            logger.info("Total number of parameters: {}".format(count_parameters(model)))
            # -------------------------------------------- Model Initialization ------------------------------------
            model.to(device)
            optim_class = get_optimizer("RAdam")
            config['optimizer'] = optim_class(model.parameters(), lr=config['lr'], weight_decay=0)
            config['loss_module'] = get_loss_module()
            save_path = os.path.join(config['save_dir'], problem, 'model_best.pth')
            tensorboard_writer = SummaryWriter('summary')
            # ---------------------------------------------- Training The Model ------------------------------------
            logger.info('Starting training...')
            trainer = SupervisedTrainer(model, train_loader, device, config['loss_module'], config['optimizer'],
                                        l2_reg=0,
                                        print_conf_mat=False)
            val_evaluator = SupervisedTrainer(model, val_loader, device, config['loss_module'],
                                              print_conf_mat=False)

            train_runner(config, model, trainer, val_evaluator, save_path)
            best_model, optimizer, start_epoch = load_model(model, save_path, config['optimizer'])
            best_model.to(device)

            best_test_evaluator = SupervisedTrainer(best_model, test_loader, device, config['loss_module'],
                                                    print_conf_mat=True)
            best_aggr_metrics_test, all_metrics = best_test_evaluator.evaluate(keep_all=True)
            print_str = 'Best Model Test Summary: '
            for k, v in best_aggr_metrics_test.items():
                print_str += '{}: {} | '.format(k, v)
            print(print_str)
            dic_position_results.append(all_metrics['total_accuracy'])
            problem_df = pd.DataFrame(dic_position_results)
            problem_df.to_csv(os.path.join(config['pred_dir'] + '/' + problem + '.csv'))

            All_Results = np.vstack((All_Results, dic_position_results))
    else:
        problem = config['single_dataset']
        config['data_dir'] = str(dataset_paths[problem])
        print(text2art(problem, font='small'))  # font='small'
        print("Now run the dataset:", problem)
        # ------------------------------------ Load Data ---------------------------------------------------------------
        logger.info("Loading Data ...")
        Data = Data_Loader(config)
        train_dataset = dataset_class(Data['train_data'], Data['train_label'])
        val_dataset = dataset_class(Data['val_data'], Data['val_label'])
        test_dataset = dataset_class(Data['test_data'], Data['test_label'])

        train_loader = DataLoader(dataset=train_dataset, batch_size=config['batch_size'], shuffle=True,
                                  pin_memory=pin_memory)
        val_loader = DataLoader(dataset=val_dataset, batch_size=config['batch_size'], shuffle=True,
                                pin_memory=pin_memory)
        test_loader = DataLoader(dataset=test_dataset, batch_size=config['batch_size'], shuffle=True,
                                 pin_memory=pin_memory)
        # --------------------------------------------------------------------------------------------------------------
        # -------------------------------------------- Build Model -----------------------------------------------------
        dic_position_results = [problem]

        logger.info("Creating model ...")
        config['Data_shape'] = Data['train_data'].shape
        channel_size, seq_len = config['Data_shape'][1], config['Data_shape'][2]
        print("Squence length:", seq_len)
        config['num_labels'] = int(max(Data['train_label'])) + 1
        model = model_factory(config)
        logger.info("Model:\n{}".format(model))
        logger.info("Total number of parameters: {}".format(count_parameters(model)))
        # -------------------------------------------- Model Initialization ------------------------------------
        model.to(device)
        optim_class = get_optimizer("RAdam")
        config['optimizer'] = optim_class(model.parameters(), lr=config['lr'], weight_decay=0)
        config['loss_module'] = get_loss_module()
        save_path = os.path.join(config['save_dir'], problem, 'model_best.pth')
        tensorboard_writer = SummaryWriter('summary')
        # ---------------------------------------------- Training The Model ------------------------------------
        logger.info('Starting training...')
        trainer = SupervisedTrainer(model, train_loader, device, config['loss_module'], config['optimizer'],
                                    l2_reg=0,
                                    print_conf_mat=False)
        val_evaluator = SupervisedTrainer(model, val_loader, device, config['loss_module'],
                                          print_conf_mat=False)

        train_runner(config, model, trainer, val_evaluator, save_path)
        best_model, optimizer, start_epoch = load_model(model, save_path, config['optimizer'])
        best_model.to(device)

        best_test_evaluator = SupervisedTrainer(best_model, test_loader, device, config['loss_module'],
                                                print_conf_mat=True)
        best_aggr_metrics_test, all_metrics = best_test_evaluator.evaluate(keep_all=True)
        print_str = 'Best Model Test Summary: '
        for k, v in best_aggr_metrics_test.items():
            print_str += '{}: {} | '.format(k, v)
        print(print_str)
        dic_position_results.append(all_metrics['total_accuracy'])
        problem_df = pd.DataFrame(dic_position_results)
        problem_df.to_csv(os.path.join(config['pred_dir'] + '/' + problem + '.csv'))

        All_Results = np.vstack((All_Results, dic_position_results))

    All_Results_df = pd.DataFrame(All_Results)
    All_Results_df.to_csv(os.path.join(config['output_dir'], 'PatchMTSC_Results.csv'))
    print(f"The results of {problem} have been saved:", os.path.join(config['output_dir'], 'PatchMTSC_Results.csv'))
