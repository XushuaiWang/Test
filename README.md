## This project is the source code for PatchMTSC.

<p align="center">
    <img src="Fig/PatchMTSC.png">
</p>    


## Datasets
PatchMTSC uses the [UEA multivariate time series classification archive](https://www.timeseriesclassification.com/).
Running `python main.py --single_dataset Libras` uses a local `.npy` cache or a complete pair of `.ts` files. It downloads Libras automatically when local data is missing. Use `python main.py --runs_number True` to prepare and run all 30 UEA datasets.

Downloads are stored under `Dataset/UEA/Multivariate_ts/` by default. You can also place a dataset folder with its `*_TRAIN.ts` and `*_TEST.ts` files directly under `Dataset/UEA/`.

UEA caches record `--Norm` and `--val_ratio`. Changing either option or opening a cache without these settings rebuilds it from the original `.ts` files.

## Patch scales

PatchMTSC defaults to patch lengths `8 16` and strides `4 8`. Each token represents a position within the patch window, aggregated across sliding patches. After within-scale encoding, each token attends to tokens from the other scales in the same sample and convolution channel. Each receiving scale learns one scalar coefficient, initialized to 1, that multiplies the incoming context before residual addition. After graph processing, the model aligns relative positions to the longest patch window and uses one learned weight per scale, shared across samples, channels, and token positions. The weights start equal and sum to one. The fused tokens are then pooled for classification. Short series use proportionally smaller windows.

Use `python main.py --patch_len 8 16 32 --stride 4 8 16` to specify scales and strides. Use `python main.py --patch_len 16 --stride 8` for the original single-scale configuration.
Use `--patch_fusion token_dynamic` for token-dependent weights and `--patch_fusion pooled` for weighting after pooling. Use the fusion mode recorded with the checkpoint when loading previous weights. Use `--patch_interaction independent` for checkpoints trained with independent scale encoders.

Each PatchMTSC Transformer branch uses a Conv-FFN. A depthwise convolution mixes neighboring token positions in the expanded hidden features before ReLU. The kernel size defaults to `3`. Set it with `python main.py --ffn_kernel_size 5`. A Conv-FFN checkpoint uses the kernel size it was trained with. Checkpoints from before Conv-FFN initialize the convolution to the identity.

## Checkpoint selection

`--key_metric loss` (default) selects the lowest validation loss. `--key_metric accuracy` selects the highest validation accuracy and breaks ties using lower validation loss. Exact ties keep the earlier epoch. Testing loads the selected weights from `checkpoints/<dataset>/model_best.pth` in the run directory.

## Credits

Some parts of the Code are taken from [ConvTran](https://github.com/Navidfoumani/ConvTran).
