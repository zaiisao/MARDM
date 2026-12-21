import torch
import torch.nn as nn
import torch.nn.functional as F

#################################################################################
#                                         AE                                    #
#################################################################################
class AE(nn.Module):
    def __init__(self, input_width=67, output_emb_width=512, down_t=2, stride_t=2, width=512, depth=3,
                 dilation_growth_rate=3, activation='relu', norm=None):
        super().__init__()
        self.output_emb_width = output_emb_width
        self.temporal_stride = stride_t ** down_t
        self.encoder = Encoder(input_width, output_emb_width, down_t, stride_t, width, depth,
                               dilation_growth_rate, activation=activation, norm=norm)
        self.decoder = Decoder(input_width, output_emb_width, down_t, stride_t, width, depth,
                               dilation_growth_rate, activation=activation, norm=norm)

    def preprocess(self, x):
        x = x.permute(0, 2, 1).float()
        return x

    def encode(self, x):
        x_in = self.preprocess(x)
        x_encoder = self.encoder(x_in)
        return x_encoder

    def encode_for_valid_lengths(self, motion, frame_lengths):
        """Encode each sequence at its true boundary, padding only latent outputs."""
        if motion.ndim != 3:
            raise ValueError("motion must have shape [B, F, C]")
        lengths = torch.as_tensor(frame_lengths, device=motion.device, dtype=torch.long)
        if lengths.shape != (len(motion),) or (lengths <= 0).any() or (lengths > motion.shape[1]).any():
            raise ValueError("invalid frame lengths")
        if (lengths % self.temporal_stride != 0).any():
            raise ValueError("frame lengths must be divisible by the AE stride")
        max_tokens = int(lengths.max()) // self.temporal_stride
        rows = []
        for i, length in enumerate(lengths.tolist()):
            z = self.encode(motion[i:i+1, :length])
            if z.shape[-1] != length // self.temporal_stride:
                raise RuntimeError("AE encoder stride mismatch")
            rows.append(F.pad(z, (0, max_tokens - z.shape[-1])))
        return torch.cat(rows, dim=0)

    def forward(self, x):
        x_in = self.preprocess(x)
        x_encoder = self.encoder(x_in)
        x_out = self.decoder(x_encoder)
        return x_out

    def decode(self, x):
        x_out = self.decoder(x)
        return x_out

    def decode_for_valid_lengths(self, latents, token_lengths):
        """Decode each sample at its own valid length, then pad the batch output.

        The temporal convolutional decoder is length-sensitive at sequence
        boundaries. Generation has historically decoded each row at the batch
        maximum latent length; this let longer rows change shorter rows' valid
        boundary outputs. Per-row decoding preserves the existing single-sample
        decode behavior and removes that batch-length dependence without changing
        any pretrained weights or ``decode`` behavior.
        """
        if latents.ndim != 3:
            raise ValueError("latents must have shape [B, C, N]")
        token_lengths = torch.as_tensor(token_lengths, device=latents.device, dtype=torch.long)
        if token_lengths.shape != (latents.shape[0],):
            raise ValueError("token_lengths must have shape [B]")
        if torch.any(token_lengths <= 0) or torch.any(token_lengths > latents.shape[-1]):
            raise ValueError("token_lengths must be positive and no greater than latent extent")
        max_frames = int(token_lengths.max().item()) * self.temporal_stride
        decoded_rows = []
        for row, length in enumerate(token_lengths.tolist()):
            decoded = self.decode(latents[row:row + 1, :, :length])
            valid_frames = length * self.temporal_stride
            if decoded.shape[1] != valid_frames:
                raise RuntimeError("AE decoder output length does not match the latent stride")
            decoded_rows.append(F.pad(decoded, (0, 0, 0, max_frames - valid_frames)))
        return torch.cat(decoded_rows, dim=0)

#################################################################################
#                                      AE Zoos                                  #
#################################################################################
def ae(**kwargs):
    return AE(output_emb_width=512, down_t=2, stride_t=2, width=512, depth=3,
                 dilation_growth_rate=3, activation='relu', norm=None, **kwargs)

AE_models = {
    'AE_Model': ae
}

#################################################################################
#                                 Inner Architectures                           #
#################################################################################
class Encoder(nn.Module):
    def __init__(self, input_emb_width=3, output_emb_width=512, down_t=2, stride_t=2, width=512, depth=3,
                 dilation_growth_rate=3, activation='relu', norm=None):
        super().__init__()
        blocks = []
        filter_t, pad_t = stride_t * 2, stride_t // 2
        blocks.append(nn.Conv1d(input_emb_width, width, 3, 1, 1))
        blocks.append(nn.ReLU())

        for i in range(down_t):
            input_dim = width
            block = nn.Sequential(
                nn.Conv1d(input_dim, width, filter_t, stride_t, pad_t),
                Resnet1D(width, depth, dilation_growth_rate, activation=activation, norm=norm),
            )
            blocks.append(block)
        blocks.append(nn.Conv1d(width, output_emb_width, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        return self.model(x)


class Decoder(nn.Module):
    def __init__(self, input_emb_width=3, output_emb_width=512, down_t=2, stride_t=2, width=512, depth=3,
                 dilation_growth_rate=3, activation='relu', norm=None):
        super().__init__()
        blocks = []
        blocks.append(nn.Conv1d(output_emb_width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        for i in range(down_t):
            out_dim = width
            block = nn.Sequential(
                Resnet1D(width, depth, dilation_growth_rate, reverse_dilation=True, activation=activation, norm=norm),
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv1d(width, out_dim, 3, 1, 1)
            )
            blocks.append(block)
        blocks.append(nn.Conv1d(width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        blocks.append(nn.Conv1d(width, input_emb_width, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        x = self.model(x)
        return x.permute(0, 2, 1)


class Resnet1D(nn.Module):
    def __init__(self, n_in, n_depth, dilation_growth_rate=1, reverse_dilation=True, activation='relu', norm=None):
        super().__init__()
        blocks = [ResConv1DBlock(n_in, n_in, dilation=dilation_growth_rate ** depth, activation=activation, norm=norm)
                  for depth in range(n_depth)]
        if reverse_dilation:
            blocks = blocks[::-1]

        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        return self.model(x)


class nonlinearity(nn.Module):
    def __init(self):
        super().__init__()

    def forward(self, x):
        return x * torch.sigmoid(x)


class ResConv1DBlock(nn.Module):
    def __init__(self, n_in, n_state, dilation=1, activation='silu', norm=None, dropout=0.2):
        super(ResConv1DBlock, self).__init__()
        padding = dilation
        self.norm = norm

        if norm == "LN":
            self.norm1 = nn.LayerNorm(n_in)
            self.norm2 = nn.LayerNorm(n_in)
        elif norm == "GN":
            self.norm1 = nn.GroupNorm(num_groups=32, num_channels=n_in, eps=1e-6, affine=True)
            self.norm2 = nn.GroupNorm(num_groups=32, num_channels=n_in, eps=1e-6, affine=True)
        elif norm == "BN":
            self.norm1 = nn.BatchNorm1d(num_features=n_in, eps=1e-6, affine=True)
            self.norm2 = nn.BatchNorm1d(num_features=n_in, eps=1e-6, affine=True)
        else:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()

        if activation == "relu":
            self.activation1 = nn.ReLU()
            self.activation2 = nn.ReLU()

        elif activation == "silu":
            self.activation1 = nonlinearity()
            self.activation2 = nonlinearity()

        elif activation == "gelu":
            self.activation1 = nn.GELU()
            self.activation2 = nn.GELU()

        self.conv1 = nn.Conv1d(n_in, n_state, 3, 1, padding, dilation)
        self.conv2 = nn.Conv1d(n_state, n_in, 1, 1, 0, )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x_orig = x
        if self.norm == "LN":
            x = self.norm1(x.transpose(-2, -1))
            x = self.activation1(x.transpose(-2, -1))
        else:
            x = self.norm1(x)
            x = self.activation1(x)

        x = self.conv1(x)

        if self.norm == "LN":
            x = self.norm2(x.transpose(-2, -1))
            x = self.activation2(x.transpose(-2, -1))
        else:
            x = self.norm2(x)
            x = self.activation2(x)

        x = self.conv2(x)
        x = self.dropout(x)
        x = x + x_orig
        return x
