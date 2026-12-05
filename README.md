## This project is the source code for PatchMTSC.

<p align="center">
    <img src="Fig/PatchMTSC.png">
</p>    


## Datasets
PatchMTSC uses the [UEA multivariate time series classification archive](https://www.timeseriesclassification.com/).
Running `python main.py --single_dataset Libras` uses a local `.npy` cache or a complete pair of `.ts` files. It downloads Libras automatically when local data is missing. Use `python main.py --runs_number True` to prepare and run all 30 UEA datasets.

Downloads are stored under `Dataset/UEA/Multivariate_ts/` by default. You can also place a dataset folder with its `*_TRAIN.ts` and `*_TEST.ts` files directly under `Dataset/UEA/`.

UEA caches record `--Norm` and `--val_ratio`. Changing either option or opening a cache without these settings rebuilds it from the original `.ts` files.

## Training devices

The default `--device auto` selects CUDA, then Apple MPS, then CPU. On Apple silicon, install an arm64 PyTorch build with MPS support and run `python main.py --device mps` to explicitly use the GPU. Use `--device cpu` or `--gpu -1` in auto mode for CPU training. With CUDA, `--gpu` selects the device index.

`--cpu_threads 0` keeps PyTorch's default CPU thread count. To set it explicitly, run `python main.py --device cpu --cpu_threads 4`.

## Temporal CNN

PatchMTSC defaults to `--temporal_cnn multiscale_3`. Three parallel 3-tap convolutions use dilations `1 2 4` to cover receptive fields of `3 5 9` time steps. The branches split `4 * emb_size` output channels as evenly as possible. Their outputs concatenate before group normalization and GELU. Each branch preserves the original time length and processes each input variable independently.

Use `--temporal_cnn multiscale` for four-branch checkpoints with receptive fields of `3 5 9 17` time steps. Use `--temporal_cnn single` for checkpoints with the original 8-tap convolution.

## Variable fusion

PatchMTSC applies sample-specific variable attention between the temporal and spatial convolutions by default (`--variable_fusion dynamic`). Time-averaged features determine one attention matrix per sample. It mixes the full temporal features across variables through a residual connection with a learnable coefficient initialized to 0.01. Single-variable inputs bypass this step. Use `--variable_fusion none` for the baseline and for checkpoints trained before variable fusion was added.

## Patch scales

PatchMTSC defaults to patch lengths `8 16` and strides `4 8`. Each token represents a position within the patch window, aggregated across sliding patches. After within-scale encoding, each token attends to tokens from the other scales in the same sample and convolution channel. Each receiving scale learns a residual coefficient initialized to 1. Each scale then runs through its own MPNN, which maps each token from `d_model_patch` to twice that width. The model aligns the results to the longest patch window, fuses them with learned scale weights and applies residual attention pooling for classification. The scale weights start equal and sum to one. Short series use proportionally smaller windows.

Use `python main.py --patch_len 8 16 32 --stride 4 8 16` to specify scales and strides. Use `python main.py --patch_len 8 --stride 4` for a single scale.
Use `--mpnn_mode per_scale_single` (default) for one MPNN per scale or `--mpnn_mode per_scale` for the original pair per scale. Use `--mpnn_mode shared` to share a pair across scales before fusion, or `--mpnn_mode unified` to run a pair after token fusion. In single-scale runs, the pair-based modes use the original per-scale pair. Use `--patch_fusion token_dynamic` for token-dependent weights or `--patch_fusion pooled` for scale weighting after graph processing and pooling. With pooled fusion, `unified` uses per-scale MPNNs. Use the MPNN mode and fusion mode recorded with the checkpoint when loading previous weights. Use `--patch_interaction independent` for checkpoints trained with independent scale encoders.

Each single MPNN defaults to `--mpnn_graph global`. The global graph selects the highest-similarity non-self neighbors per node from the whole scale. `--mpnn_global_topk` sets the limit and defaults to `3`. Each node keeps its self edge, and `--weight_decay` controls the total weight assigned to its neighbors. When decay is `0`, the `global` and `local_global` modes skip graph scoring and neighbor aggregation and apply the MPNN layers directly to each node.

Use `--mpnn_graph local_global` to fuse adjacent positions with the global graph through a learned weight or to load earlier local/global checkpoints. Use `--mpnn_global_topk 0` for dense global neighbors in either mode. Saved configurations without a top-k value use the dense graph when loaded directly. Use `--mpnn_graph distance` for the original distance graph. Pair-based MPNN modes use the distance graph.

Each PatchMTSC Transformer branch uses a Conv-FFN. A depthwise convolution mixes neighboring token positions in the expanded hidden features before ReLU. The CLI defaults to a kernel size of `7`. Set it with `python main.py --ffn_kernel_size 5`. A Conv-FFN checkpoint uses the kernel size it was trained with. Checkpoints from before Conv-FFN initialize the convolution to the identity.

## Experiment results

Run `python main.py --single_dataset ERing --run_name decay-0` to label an experiment. By default, single-dataset runs are stored under `Results/<archive>/<dataset>/<run>/`. Batch runs are stored under `Results/<archive>/batch/<run>/` with each dataset's files under `datasets/<dataset>/`. Run names include a timestamp, seed, optional label and unique suffix. Set `--output_dir` to use a different results root.

- `configuration.json` records the run arguments. `summary.csv` records one row per completed dataset and is updated after each dataset finishes.
- `metrics.json` records the selected epoch, validation and test metrics, split sizes and training time. `history.csv` records training loss and validation metrics for every epoch.
- `predictions.csv` stores test labels, predicted labels and confidence by zero-based test sample index. `tensorboard/` contains the training and validation events.
- `checkpoints/model_best.pth` contains the weights used for testing. `--key_metric accuracy` (default) selects the highest validation accuracy and breaks ties using lower validation loss. `--key_metric loss` selects the lowest validation loss. Exact ties keep the earlier epoch.

## Credits

Some parts of the Code are taken from [ConvTran](https://github.com/Navidfoumani/ConvTran).
