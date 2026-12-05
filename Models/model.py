import torch
import numpy as np
from torch import nn
from torch import Tensor
import torch.nn.functional as F
from Models.AbsolutePositionalEncoding import tAPE, AbsolutePositionalEncoding, LearnablePositionalEncoding
from Models.Attention import Attention, Attention_Rel_Scl, Attention_Rel_Vec
from Models.RevIN import RevIN


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Permute(nn.Module):
    def forward(self, x):
        return x.permute(1, 0, 2)


def model_factory(config):
    if config['Net_Type'][0] == 'T':
        model = Transformer(config, num_classes=config['num_labels'])
    elif config['Net_Type'][0] == 'CC-T':
        model = CasualConvTran(config, num_classes=config['num_labels'])
    else:
        model = PatchMTSC(config, num_classes=config['num_labels'])

    return model


class Flatten_Head(nn.Module):
    def __init__(self, individual, n_vars, nf, target_window, head_dropout=0):
        super().__init__()

        self.individual = individual
        self.n_vars = n_vars

        if self.individual:
            self.linears = nn.ModuleList()
            self.dropouts = nn.ModuleList()
            self.flattens = nn.ModuleList()
            for i in range(self.n_vars):
                self.flattens.append(nn.Flatten(start_dim=-2))
                self.linears.append(nn.Linear(nf, target_window))
                self.dropouts.append(nn.Dropout(head_dropout))
        else:
            self.flatten = nn.Flatten(start_dim=-2)
            self.linear = nn.Linear(nf, target_window)
            self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        if self.individual:
            x_out = []
            for i in range(self.n_vars):
                z = self.flattens[i](x[:, i, :, :])  # z: [bs x d_model * patch_num]
                z = self.linears[i](z)  # z: [bs x target_window]
                z = self.dropouts[i](z)
                x_out.append(z)
            x = torch.stack(x_out, dim=1)  # x: [bs x nvars x target_window]
        else:
            x = self.flatten(x)
            x = self.linear(x)
            x = self.dropout(x)
        return x


class Transformer(nn.Module):
    def __init__(self, config, num_classes):
        super().__init__()
        # Parameters Initialization -----------------------------------------------
        channel_size, seq_len = config['Data_shape'][1], config['Data_shape'][2]
        emb_size = config['emb_size']
        num_heads = config['num_heads']
        dim_ff = config['dim_ff']
        self.Fix_pos_encode = config['Fix_pos_encode']
        self.Rel_pos_encode = config['Rel_pos_encode']
        # Embedding Layer -----------------------------------------------------------
        self.embed_layer = nn.Sequential(
            nn.Linear(channel_size, emb_size),
            nn.LayerNorm(emb_size, eps=1e-5)
        )

        if self.Fix_pos_encode == 'Sin':
            self.Fix_Position = tAPE(emb_size, dropout=config['dropout'], max_len=seq_len)
        elif config['Fix_pos_encode'] == 'Learn':
            self.Fix_Position = LearnablePositionalEncoding(emb_size, dropout=config['dropout'], max_len=seq_len)

        self.LayerNorm1 = nn.LayerNorm(emb_size, eps=1e-5)
        self.LayerNorm2 = nn.LayerNorm(emb_size, eps=1e-5)
        if self.Rel_pos_encode == 'Scalar':
            self.attention_layer = Attention_Rel_Scl(emb_size, num_heads, seq_len, config['dropout'])
        elif self.Rel_pos_encode == 'Vector':
            self.attention_layer = Attention_Rel_Vec(emb_size, num_heads, seq_len, config['dropout'])
        else:
            self.attention_layer = Attention(emb_size, num_heads, config['dropout'])

        self.FeedForward = nn.Sequential(
            nn.Linear(emb_size, dim_ff),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(dim_ff, emb_size),
            nn.Dropout(config['dropout']))

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self.out = nn.Linear(emb_size, num_classes)

    def forward(self, x):
        x_src = self.embed_layer(x.permute(0, 2, 1))
        if self.Fix_pos_encode != 'None':
            x_src = self.Fix_Position(x_src)
        att = x_src + self.attention_layer(x_src)
        att = self.LayerNorm1(att)
        out = att + self.FeedForward(att)
        out = self.LayerNorm2(out)

        out = out.permute(0, 2, 1)
        out = self.gap(out)
        out = self.flatten(out)
        out = self.out(out)
        # out = out.permute(1, 0, 2)
        # out = self.out(out[-1])

        return out


def _resolve_patch_scales(config, seq_len):
    lengths = config['patch_len']
    if isinstance(lengths, int):
        lengths = [lengths]
    if seq_len < 1 or not lengths or any(length < 1 for length in lengths):
        raise ValueError('Sequence and patch lengths must be positive.')

    strides = config.get('stride')
    if strides is None:
        strides = [max(1, length // 2) for length in lengths]
    elif isinstance(strides, int):
        strides = [strides]
    if len(strides) == 1:
        strides = strides * len(lengths)
    if len(strides) != len(lengths) or any(stride < 1 for stride in strides):
        raise ValueError('Provide one positive stride or one positive stride per patch length.')

    if len(lengths) == 1:
        end_padding = strides[0] if config['padding_patch'] == 'end' else 0
        if lengths[0] <= seq_len + end_padding:
            return ((lengths[0], strides[0]),)

    # Shrink the scales together on short series to retain distinct window sizes.
    ratio = min(1.0, seq_len / max(lengths))
    return tuple(dict.fromkeys(
        (max(1, round(length * ratio)), max(1, round(stride * ratio)))
        for length, stride in zip(lengths, strides)
    ))


class DepthwiseConvReLU(nn.Module):
    _version = 2

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        if kernel_size < 1:
            raise ValueError('Conv-FFN kernel size must be a positive integer.')
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size,
                              padding='same', groups=channels, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(self._identity_kernel())

    def _identity_kernel(self):
        kernel = torch.zeros_like(self.conv.weight)
        # With same padding, the left padding sets the tap aligned to the input position.
        kernel[..., (kernel.size(-1) - 1) // 2] = 1
        return kernel

    def forward(self, x):
        if (
            x.device.type == 'cpu'
            and x.dtype in (torch.float32, torch.float64)
            and x.dtype == self.conv.weight.dtype
            and not torch.is_autocast_enabled('cpu')
            and x.size(-1) == self.conv.in_channels
            and x.size(1) > 0
        ):
            convolved = self._convolve_cpu(x)
        else:
            convolved = self.conv(x.transpose(1, 2)).transpose(1, 2).contiguous()
        return F.relu(convolved)

    def _convolve_cpu(self, x):
        weights = self.conv.weight[:, 0, :]
        kernel_size = weights.size(-1)
        time_steps = x.size(1)
        # Match Conv1d's 'same' padding, including the extra right pad for even kernels.
        left = (kernel_size - 1) // 2
        right = kernel_size - 1 - left
        padded = F.pad(x, (0, 0, left, right))

        convolved = padded[:, :time_steps] * weights[:, 0]
        for offset in range(1, kernel_size):
            window = padded[:, offset:offset + time_steps]
            convolved = torch.addcmul(convolved, window, weights[:, offset])
        return convolved.contiguous()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Older FFNs had only a ReLU at this position.
        key = prefix + 'conv.weight'
        if local_metadata.get('version', 1) < 2 and key not in state_dict:
            state_dict[key] = self._identity_kernel()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)


class PatchScaleEncoder(nn.Module):
    def __init__(self, config, seq_len, patch_len, stride, *, with_mpnn=True, single_mpnn=False,
                 graph_mode='distance', with_pool=True):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        patch_dim = config['d_model_patch']
        dropout = config['dropout']
        num_heads = config['num_heads']
        dim_ff = config['dim_ff']

        end_padding = stride if config['padding_patch'] == 'end' else 0
        self.padding_patch_layer = nn.ReplicationPad1d((0, end_padding)) if end_padding else nn.Identity()
        patch_count = (seq_len + end_padding - patch_len) // stride + 1
        self.W_P = nn.Linear(patch_count, patch_dim)

        positional_encoders = {
            'tAPE': tAPE,
            'Sin': AbsolutePositionalEncoding,
            'Learn': LearnablePositionalEncoding,
        }
        positional_encoder = positional_encoders.get(config['Fix_pos_encode'])
        self.Fix_Position = (
            positional_encoder(patch_dim, dropout=dropout, max_len=patch_len)
            if positional_encoder is not None else nn.Identity()
        )

        if config['Rel_pos_encode'] == 'eRPE':
            self.attention_layer = Attention_Rel_Scl(patch_dim, num_heads, patch_len, dropout)
        elif config['Rel_pos_encode'] == 'Vector':
            self.attention_layer = Attention_Rel_Vec(patch_dim, num_heads, patch_len, dropout)
        else:
            self.attention_layer = Attention(patch_dim, num_heads, dropout)

        self.LayerNorm = nn.LayerNorm(patch_dim, eps=1e-5)
        self.LayerNorm2 = nn.LayerNorm(patch_dim, eps=1e-5)
        self.FeedForward = nn.Sequential(
            nn.Linear(patch_dim, dim_ff),
            DepthwiseConvReLU(dim_ff, config.get('ffn_kernel_size', 3)),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, patch_dim),
            nn.Dropout(dropout),
        )
        self.single_mpnn = None
        if with_mpnn:
            output_dim = 2 * patch_dim if single_mpnn else patch_dim
            graph = GraphConvpoolMPNN_block_v6(
                patch_dim, output_dim, 9, 9, patch_len, decay=config['weight_decay'], graph_mode=graph_mode,
            )
            if single_mpnn:
                self.single_mpnn = graph
            else:
                self.MPNN1 = graph
                self.MPNN2 = GraphConvpoolMPNN_block_v6(
                    patch_dim, patch_dim, 9, 9, patch_len, decay=config['weight_decay'],
                )
            if with_pool:
                self.pap = ResidualAttentionPooling(output_dim, config['pap_dropout'])

    def encode_tokens(self, x):
        patches = self.padding_patch_layer(x).unfold(-1, self.patch_len, self.stride)
        # Project across patches at each position within the window.
        patch_positions = patches.flatten(0, 1).transpose(1, 2)
        if x.device.type == 'mps':
            # MPS linear projection needs a materialized tensor for overlapping windows.
            patch_positions = patch_positions.contiguous()
        tokens = self.W_P(patch_positions)
        attention = self.LayerNorm(tokens + self.attention_layer(self.Fix_Position(tokens)))
        return self.LayerNorm2(attention + self.FeedForward(attention))

    def graph_tokens(self, encoded):
        if self.single_mpnn is not None:
            return (self.single_mpnn(encoded),)
        return self.MPNN1(encoded), self.MPNN2(encoded)

    def pool_tokens(self, encoded, batch_size):
        features = torch.cat(tuple(self.pap(branch) for branch in self.graph_tokens(encoded)), dim=-1)
        return features.reshape(batch_size, -1)

    def forward(self, x):
        return self.pool_tokens(self.encode_tokens(x), x.size(0))


class CrossScaleAttention(nn.Module):
    _version = 2

    def __init__(self, lengths, dim, heads, dropout):
        super().__init__()
        self.lengths = tuple(lengths)
        self.alpha = nn.Parameter(torch.ones(len(self.lengths)))
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        scale_ids = torch.arange(len(lengths)).repeat_interleave(torch.tensor(lengths))
        self.register_buffer('scale_ids', scale_ids, persistent=False)
        # Each query can attend to every position in every other scale.
        self.register_buffer('same_scale', scale_ids[:, None] == scale_ids[None, :], persistent=False)

    def forward(self, branches):
        # The leading dimension pairs a sample with one shared convolution channel.
        tokens = torch.cat(branches, dim=1)
        context, _ = self.attention(tokens, tokens, tokens, attn_mask=self.same_scale, need_weights=False)
        strength = self.alpha[self.scale_ids].to(context.dtype).view(1, -1, 1)
        return (tokens + strength * context).split(self.lengths, dim=1)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Earlier checkpoints added the full context to every receiving scale.
        if local_metadata.get('version', 1) < 2 and prefix + 'attention.in_proj_weight' in state_dict:
            state_dict.setdefault(prefix + 'alpha', torch.ones_like(self.alpha))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)


class TokenScaleFusion(nn.Module):
    def __init__(self, token_dim, target_length, *, num_learned_scales=None):
        super().__init__()
        self.target_length = target_length
        self.scorer = None
        self.scale_logits = None
        if num_learned_scales is None:
            self.scorer = nn.Linear(token_dim, 1, bias=False)
            nn.init.zeros_(self.scorer.weight)
        else:
            self.scale_logits = nn.Parameter(torch.zeros(num_learned_scales))

    def forward(self, scale_tokens):
        aligned = []
        for tokens in scale_tokens:
            if tokens.size(1) != self.target_length:
                # Align relative positions within windows of different lengths.
                tokens = F.interpolate(tokens.transpose(1, 2), size=self.target_length,
                                       mode='linear', align_corners=True).transpose(1, 2)
            aligned.append(tokens)
        features = torch.stack(aligned, dim=2)  # [batch * channels, tokens, scales, features]
        if self.scale_logits is None:
            weights = self.scorer(features).softmax(dim=2)
        else:
            weights = self.scale_logits.softmax(dim=0).to(features.dtype).view(1, 1, -1, 1)
        return (features * weights).sum(dim=2)


class MultiReceptiveFieldTemporalConv(nn.Module):
    def __init__(self, feature_dim, dilations):
        super().__init__()
        branch_width, extra_channels = divmod(feature_dim, len(dilations))
        self.branches = nn.ModuleList(
            nn.Conv2d(1, branch_width + int(index < extra_channels), kernel_size=(1, 3),
                      dilation=(1, dilation), padding=(0, dilation))
            for index, dilation in enumerate(dilations)
        )

    def forward(self, x):
        return torch.cat([branch(x) for branch in self.branches], dim=1)


class DynamicVariableFusion(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        attention_dim = min(16, feature_dim)
        self.query = nn.Linear(feature_dim, attention_dim, bias=False)
        self.key = nn.Linear(feature_dim, attention_dim, bias=False)
        self.scale = attention_dim ** -0.5
        self.strength = nn.Parameter(torch.tensor(0.01))

    def forward(self, features):
        # Pool time only for scoring. Each variable contributes its full time series as values.
        descriptors = features.mean(dim=-1).transpose(1, 2)
        scores = torch.bmm(self.query(descriptors), self.key(descriptors).transpose(1, 2))
        weights = (scores * self.scale).softmax(dim=-1)
        context = torch.einsum('bij,bfjt->bfit', weights, features)
        return features + self.strength * context


class PatchMTSC(nn.Module):
    _temporal_weight_keys = {
        # Match the fourth branch before the first branch shared by both variants.
        'multiscale': 'embed_layer.0.branches.3.weight',
        'multiscale_3': 'embed_layer.0.branches.0.weight',
        'single': 'embed_layer.0.weight',
    }
    _fusion_weight_keys = {
        'learned_weighted': 'token_fusion.scale_logits',
        'token_dynamic': 'token_fusion.scorer.weight',
        'pooled': 'scale_scorer.weight',
    }
    _mpnn_weight_keys = {
        'per_scale_single': 'scale_encoders.0.single_mpnn.graph_construction.mapping.weight',
        'shared': 'shared_mpnn.0.graph_construction.mapping.weight',
        'unified': 'fused_mpnn.0.graph_construction.mapping.weight',
        'per_scale': 'scale_encoders.0.MPNN1.graph_construction.mapping.weight',
    }

    def __init__(self, config, num_classes):
        super().__init__()
        channel_size, seq_len = config['Data_shape'][1:3]
        emb_size = config['emb_size']
        if any(width < 4 or width % 4 for width in (emb_size, config['d_model_patch'])):
            raise ValueError('PatchMTSC GroupNorm requires emb_size and d_model_patch to be positive multiples of 4.')
        self.temporal_cnn = config.get('temporal_cnn', 'multiscale_3')
        if self.temporal_cnn not in self._temporal_weight_keys:
            raise ValueError(f'Unsupported temporal CNN: {self.temporal_cnn}')
        if self.temporal_cnn == 'single':
            temporal_conv = nn.Conv2d(1, emb_size * 4, kernel_size=(1, 8), padding='same')
        else:
            dilations = (1, 2, 4, 8) if self.temporal_cnn == 'multiscale' else (1, 2, 4)
            temporal_conv = MultiReceptiveFieldTemporalConv(emb_size * 4, dilations)
        self.embed_layer = nn.Sequential(
            temporal_conv,
            nn.GroupNorm(4, emb_size * 4),
            nn.GELU(),
        )
        self.embed_layer2 = nn.Sequential(
            nn.Conv2d(emb_size * 4, emb_size, kernel_size=(channel_size, 1)),
            nn.GroupNorm(4, emb_size),
            nn.GELU(),
        )

        scales = _resolve_patch_scales(config, seq_len)
        fusion_mode = config.get('patch_fusion', 'learned_weighted')
        if fusion_mode not in self._fusion_weight_keys:
            raise ValueError(f'Unsupported patch fusion mode: {fusion_mode}')
        self.fusion_mode = fusion_mode if len(scales) > 1 else None
        # Checkpoint configurations predating this option used per-scale graphs.
        mpnn_mode = config.get('mpnn_mode', 'per_scale')
        if mpnn_mode not in self._mpnn_weight_keys:
            raise ValueError(f'Unsupported MPNN mode: {mpnn_mode}')
        use_fused_mpnn = mpnn_mode == 'unified' and self.fusion_mode in ('learned_weighted', 'token_dynamic')
        use_shared_mpnn = mpnn_mode == 'shared' and self.fusion_mode is not None
        use_single_mpnn = mpnn_mode == 'per_scale_single'
        self.mpnn_mode = mpnn_mode if use_fused_mpnn or use_shared_mpnn or use_single_mpnn else 'per_scale'
        # Earlier configurations used distance decay on a single graph.
        graph_mode = config.get('mpnn_graph', 'distance')
        if graph_mode not in ('distance', 'local_global'):
            raise ValueError(f'Unsupported MPNN graph mode: {graph_mode}')
        self.mpnn_graph = graph_mode if use_single_mpnn else 'distance'
        self.scale_encoders = nn.ModuleList(
            PatchScaleEncoder(config, seq_len, patch_len, stride,
                              with_mpnn=not (use_fused_mpnn or use_shared_mpnn),
                              single_mpnn=use_single_mpnn, graph_mode=self.mpnn_graph,
                              with_pool=self.fusion_mode in (None, 'pooled'))
            for patch_len, stride in scales
        )
        self.cross_scale = None
        if len(scales) > 1 and config.get('patch_interaction', 'cross_attention') == 'cross_attention':
            self.cross_scale = CrossScaleAttention(
                [length for length, _ in scales], config['d_model_patch'],
                config['num_heads'], config['dropout'],
            )
        patch_dim = config['d_model_patch']
        feature_dim = emb_size * (2 * patch_dim)
        self.fused_mpnn = None
        self.shared_mpnn = None
        self.token_fusion = None
        self.scale_scorer = None
        target_length = max(length for length, _ in scales)
        if self.fusion_mode == 'pooled':
            self.scale_scorer = nn.Linear(feature_dim, 1, bias=False)
        elif self.fusion_mode is not None:
            self.token_fusion = TokenScaleFusion(
                patch_dim if use_fused_mpnn else 2 * patch_dim, target_length,
                num_learned_scales=len(scales) if fusion_mode == 'learned_weighted' else None,
            )
        if self.token_fusion is not None or use_shared_mpnn:
            self.token_pool = ResidualAttentionPooling(2 * patch_dim, config['pap_dropout'])
        if use_fused_mpnn or use_shared_mpnn:
            graphs = nn.ModuleList(
                GraphConvpoolMPNN_block_v6(patch_dim, patch_dim, 9, 9, target_length,
                                           decay=config['weight_decay'])
                for _ in range(2)
            )
            if use_fused_mpnn:
                self.fused_mpnn = graphs
            else:
                self.shared_mpnn = graphs
        self.out = nn.Linear(feature_dim, num_classes)
        # Configurations saved before variable fusion used only the spatial convolution.
        variable_mode = config.get('variable_fusion', 'none')
        if variable_mode not in ('dynamic', 'none'):
            raise ValueError(f'Unsupported variable fusion mode: {variable_mode}')
        self.variable_fusion = (
            DynamicVariableFusion(emb_size * 4)
            if variable_mode == 'dynamic' and channel_size > 1 else nn.Identity()
        )

    def forward(self, x):
        features = self.embed_layer(x.unsqueeze(1))
        embedded = self.embed_layer2(self.variable_fusion(features)).squeeze(2)
        if self.cross_scale is None and self.token_fusion is None and self.shared_mpnn is None:
            scale_features = [encoder(embedded) for encoder in self.scale_encoders]
        else:
            tokens = [encoder.encode_tokens(embedded) for encoder in self.scale_encoders]
            if self.cross_scale is not None:
                tokens = self.cross_scale(tokens)
            if self.fused_mpnn is not None:
                fused = self.token_fusion(tokens)
                graph_features = torch.cat([mpnn(fused) for mpnn in self.fused_mpnn], dim=-1)
                return self.out(self.token_pool(graph_features).reshape(x.size(0), -1))
            if self.shared_mpnn is not None or self.token_fusion is not None:
                if self.shared_mpnn is not None:
                    scale_tokens = [
                        torch.cat([mpnn(branch) for mpnn in self.shared_mpnn], dim=-1)
                        for branch in tokens
                    ]
                else:
                    scale_tokens = [
                        torch.cat(encoder.graph_tokens(branch), dim=-1)
                        for encoder, branch in zip(self.scale_encoders, tokens)
                    ]
                if self.token_fusion is not None:
                    graph_features = self.token_fusion(scale_tokens)
                    return self.out(self.token_pool(graph_features).reshape(x.size(0), -1))
                scale_features = [self.token_pool(branch).reshape(x.size(0), -1) for branch in scale_tokens]
            else:
                scale_features = [
                    encoder.pool_tokens(branch, x.size(0)) for encoder, branch in zip(self.scale_encoders, tokens)
                ]
        if self.scale_scorer is None:
            return self.out(scale_features[0])

        features = torch.stack(scale_features, dim=1)
        weights = self.scale_scorer(features).softmax(dim=1)
        return self.out((features * weights).sum(dim=1))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Detect architecture mismatches even when the training loader uses strict=False.
        checkpoint_temporal = next(
            (mode for mode, key in self._temporal_weight_keys.items() if prefix + key in state_dict), None,
        )
        if checkpoint_temporal is not None and checkpoint_temporal != self.temporal_cnn:
            error_msgs.append(f'Load this checkpoint with --temporal_cnn {checkpoint_temporal}.')
            return
        has_variable_fusion = prefix + 'variable_fusion.query.weight' in state_dict
        if has_variable_fusion != isinstance(self.variable_fusion, DynamicVariableFusion):
            mode = 'dynamic' if has_variable_fusion else 'none'
            error_msgs.append(f'Load this checkpoint with --variable_fusion {mode}.')
            return
        checkpoint_fusion = next(
            (mode for mode, key in self._fusion_weight_keys.items() if prefix + key in state_dict), None,
        )
        if checkpoint_fusion is not None:
            if checkpoint_fusion != self.fusion_mode:
                error_msgs.append(f'Load this multiscale checkpoint with --patch_fusion {checkpoint_fusion}.')
                return
            has_interaction = prefix + 'cross_scale.attention.in_proj_weight' in state_dict
            if has_interaction != (self.cross_scale is not None):
                mode = 'cross_attention' if has_interaction else 'independent'
                error_msgs.append(f'Load this multiscale checkpoint with --patch_interaction {mode}.')
                return
        # Older checkpoints stored the one encoder's parameters directly on PatchMTSC.
        legacy_single_scale = prefix + 'W_P.weight' in state_dict
        if legacy_single_scale and len(self.scale_encoders) != 1:
            error_msgs.append('Load a single-scale PatchMTSC checkpoint using one patch length and stride.')
            return
        checkpoint_mpnn = 'per_scale' if legacy_single_scale else next(
            (mode for mode, key in self._mpnn_weight_keys.items() if prefix + key in state_dict), None,
        )
        if checkpoint_mpnn is not None and checkpoint_mpnn != self.mpnn_mode:
            error_msgs.append(f'Load this checkpoint with --mpnn_mode {checkpoint_mpnn}.')
            return
        if checkpoint_mpnn == 'per_scale_single':
            gate_key = prefix + 'scale_encoders.0.single_mpnn.graph_construction.global_logit'
            checkpoint_graph = 'local_global' if gate_key in state_dict else 'distance'
            if checkpoint_graph != self.mpnn_graph:
                error_msgs.append(f'Load this checkpoint with --mpnn_graph {checkpoint_graph}.')
                return
        if legacy_single_scale:
            for name in self.scale_encoders[0].state_dict():
                old_key = prefix + name
                if old_key in state_dict:
                    state_dict[prefix + 'scale_encoders.0.' + name] = state_dict.pop(old_key)

        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)


class CasualConvTran(nn.Module):
    def __init__(self, config, num_classes):
        super().__init__()
        # Parameters Initialization -----------------------------------------------
        channel_size, seq_len = config['Data_shape'][1], config['Data_shape'][2]
        emb_size = config['emb_size']
        num_heads = config['num_heads']
        dim_ff = config['dim_ff']
        self.Fix_pos_encode = config['Fix_pos_encode']
        self.Rel_pos_encode = config['Rel_pos_encode']
        # Embedding Layer -----------------------------------------------------------
        self.causal_Conv1 = nn.Sequential(CausalConv1d(channel_size, emb_size, kernel_size=8, stride=2, dilation=1),
                                          nn.BatchNorm1d(emb_size), nn.GELU())

        self.causal_Conv2 = nn.Sequential(CausalConv1d(emb_size, emb_size, kernel_size=5, stride=2, dilation=2),
                                          nn.BatchNorm1d(emb_size), nn.GELU())

        self.causal_Conv3 = nn.Sequential(CausalConv1d(emb_size, emb_size, kernel_size=3, stride=2, dilation=2),
                                          nn.BatchNorm1d(emb_size), nn.GELU())

        if self.Fix_pos_encode == 'tAPE':
            self.Fix_Position = tAPE(emb_size, dropout=config['dropout'], max_len=seq_len)
        elif self.Fix_pos_encode == 'Sin':
            self.Fix_Position = tAPE(emb_size, dropout=config['dropout'], max_len=seq_len)
        elif config['Fix_pos_encode'] == 'Learn':
            self.Fix_Position = LearnablePositionalEncoding(emb_size, dropout=config['dropout'], max_len=seq_len)

        if self.Rel_pos_encode == 'eRPE':
            self.attention_layer = Attention_Rel_Scl(emb_size, num_heads, seq_len, config['dropout'])
        elif self.Rel_pos_encode == 'Vector':
            self.attention_layer = Attention_Rel_Vec(emb_size, num_heads, seq_len, config['dropout'])
        else:
            self.attention_layer = Attention(emb_size, num_heads, config['dropout'])

        self.LayerNorm = nn.LayerNorm(emb_size, eps=1e-5)
        self.LayerNorm2 = nn.LayerNorm(emb_size, eps=1e-5)

        self.FeedForward = nn.Sequential(
            nn.Linear(emb_size, dim_ff),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(dim_ff, emb_size),
            nn.Dropout(config['dropout']))

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self.out = nn.Linear(emb_size, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x_src = self.embed_layer(x)
        x_src = self.embed_layer2(x_src).squeeze(2)
        x_src = x_src.permute(0, 2, 1)
        if self.Fix_pos_encode != 'None':
            x_src_pos = self.Fix_Position(x_src)
            att = x_src + self.attention_layer(x_src_pos)
        else:
            att = x_src + self.attention_layer(x_src)
        att = self.LayerNorm(att)
        out = att + self.FeedForward(att)
        out = self.LayerNorm2(out)
        out = out.permute(0, 2, 1)
        out = self.gap(out)
        out = self.flatten(out)
        out = self.out(out)

        return out


class CausalConv1d(nn.Conv1d):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 dilation=1,
                 groups=1,
                 bias=True):
        super(CausalConv1d, self).__init__(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias)

        self.__padding = (kernel_size - 1) * dilation

    def forward(self, x):
        return super(CausalConv1d, self).forward(nn.functional.pad(x, (self.__padding, 0)))

class Dot_Graph_Construction_weights(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.mapping = nn.Linear(input_dim, input_dim)

    def edge_scores(self, node_features):
        projected = self.mapping(node_features)
        return torch.bmm(projected, projected.transpose(1, 2))

    def forward(self, node_features, distance_weights=None):
        scores = self.edge_scores(node_features)
        identity = torch.eye(scores.size(1), device=scores.device)
        neighbors = F.leaky_relu(scores - identity * 1e8).softmax(dim=-1)
        adjacency = neighbors + identity
        return adjacency if distance_weights is None else adjacency * distance_weights


class LocalGlobalGraph(Dot_Graph_Construction_weights):
    def __init__(self, input_dim):
        super().__init__(input_dim)
        self.global_logit = nn.Parameter(torch.zeros(()))

    def forward(self, node_features, distance_weights):
        num_nodes = node_features.size(1)
        if num_nodes == 1:
            return torch.ones_like(node_features[..., :1])

        positions = torch.arange(num_nodes, device=node_features.device)
        offsets = (positions[:, None] - positions[None, :]).abs()
        self_edges = offsets == 0
        scores = F.leaky_relu(self.edge_scores(node_features)).masked_fill(self_edges, float('-inf'))
        global_neighbors = scores.softmax(dim=-1)
        local_neighbors = scores.masked_fill(offsets > 1, float('-inf')).softmax(dim=-1)

        # Redistribute the original neighbor weight without changing its total or the self edge.
        neighbor_mass = (global_neighbors * distance_weights).sum(dim=-1, keepdim=True)
        global_weight = self.global_logit.sigmoid().to(local_neighbors.dtype)
        neighbors = torch.lerp(local_neighbors, global_neighbors, global_weight)
        return self_edges + neighbor_mass * neighbors


def Mask_Matrix(num_node, time_length, decay_rate):
    positions = torch.arange(time_length)
    distances = (positions[:, None] - positions[None, :]).abs()
    return torch.pow(float(decay_rate), distances)

class MPNN_mk_v2(nn.Module):
    def __init__(self, input_dimension, outpuut_dinmension, k):
        super(MPNN_mk_v2, self).__init__()
        self.way_multi_field = 'sum'
        self.k = k
        theta = []
        for kk in range(self.k):
            theta.append(nn.Linear(input_dimension, outpuut_dinmension))
        self.theta = nn.ModuleList(theta)
        self.bn1 = nn.GroupNorm(4, outpuut_dinmension)

    def forward(self, X, A):
        GCN_output_ = []
        for kk in range(self.k):
            if kk == 0:
                A_ = A
            else:
                A_ = torch.bmm(A_,A)
            out_k = self.theta[kk](torch.bmm(A_,X))
            GCN_output_.append(out_k)

        if self.way_multi_field == 'cat':
            GCN_output_ = torch.cat(GCN_output_, -1)

        elif self.way_multi_field == 'sum':
            GCN_output_ = sum(GCN_output_)

        GCN_output_ = torch.transpose(GCN_output_, -1, -2)
        GCN_output_ = self.bn1(GCN_output_)
        GCN_output_ = torch.transpose(GCN_output_, -1, -2)

        return F.leaky_relu(GCN_output_)


class GraphConvpoolMPNN_block_v6(nn.Module):
    def __init__(self, input_dim, output_dim, num_sensors, time_length, time_window_size, decay, *,
                 graph_mode='distance'):
        super(GraphConvpoolMPNN_block_v6, self).__init__()
        self.time_window_size = time_window_size
        self.output_dim = output_dim

        graph_constructor = LocalGlobalGraph if graph_mode == 'local_global' else Dot_Graph_Construction_weights
        self.graph_construction = graph_constructor(input_dim)
        self.BN = nn.GroupNorm(4, input_dim)

        self.MPNN = MPNN_mk_v2(input_dim, output_dim, k=1)

        self.register_buffer('pre_relation', Mask_Matrix(num_sensors, time_window_size, decay), persistent=False)


    def forward(self, x):
        num_nodes = x.size(1)
        if num_nodes > self.time_window_size:
            raise ValueError(f'MPNN supports up to {self.time_window_size} nodes, received {num_nodes}.')
        # The leading submatrix gives the same relative-distance weights for a shorter scale.
        distance_weights = self.pre_relation[:num_nodes, :num_nodes]
        A_input = self.graph_construction(x, distance_weights)

        input_con_ = torch.transpose(x, -1, -2)
        input_con_ = self.BN(input_con_)
        input_con_ = torch.transpose(input_con_, -1, -2)
        X_output = self.MPNN(input_con_, A_input)

        return X_output


class ResidualAttentionPooling(nn.Module):
    _version = 2
    _initial_strength = 0.1

    def __init__(self, feature_dim, dropout):
        super().__init__()
        self.scorer = nn.Linear(feature_dim, 1, bias=False)
        nn.init.zeros_(self.scorer.weight)
        self.strength = nn.Parameter(torch.tensor(self._initial_strength))
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens):
        mean = tokens.mean(dim=1)
        weights = self.scorer(tokens).softmax(dim=1)
        attended = (tokens * weights).sum(dim=1)
        return self.dropout(mean + self.strength * (attended - mean))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Average pooling had no weights. Uniform attention reproduces its output.
        if local_metadata.get('version', 1) < 2:
            state_dict.setdefault(prefix + 'scorer.weight', torch.zeros_like(self.scorer.weight))
            state_dict.setdefault(prefix + 'strength', torch.full_like(self.strength, self._initial_strength))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
