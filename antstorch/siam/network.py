"""Pure-PyTorch nnU-Net v2 U-Net architectures for native SIAM inference.

Matches ``dynamic_network_architectures`` parameter hierarchy and state-dict keys
(``PlainConvUNet`` and ``ResidualEncoderUNet``) so published SIAM checkpoints
load with ``strict=True`` without requiring ``nnunetv2`` or
``dynamic_network_architectures``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


_CONV_OPS: dict[str, type[nn.Module]] = {
    "Conv2d": nn.Conv2d,
    "torch.nn.Conv2d": nn.Conv2d,
    "torch.nn.modules.conv.Conv2d": nn.Conv2d,
    "Conv3d": nn.Conv3d,
    "torch.nn.Conv3d": nn.Conv3d,
    "torch.nn.modules.conv.Conv3d": nn.Conv3d,
}

_NORM_OPS: dict[str, type[nn.Module]] = {
    "InstanceNorm2d": nn.InstanceNorm2d,
    "torch.nn.InstanceNorm2d": nn.InstanceNorm2d,
    "torch.nn.modules.instancenorm.InstanceNorm2d": nn.InstanceNorm2d,
    "InstanceNorm3d": nn.InstanceNorm3d,
    "torch.nn.InstanceNorm3d": nn.InstanceNorm3d,
    "torch.nn.modules.instancenorm.InstanceNorm3d": nn.InstanceNorm3d,
    "BatchNorm2d": nn.BatchNorm2d,
    "torch.nn.BatchNorm2d": nn.BatchNorm2d,
    "torch.nn.modules.batchnorm.BatchNorm2d": nn.BatchNorm2d,
    "BatchNorm3d": nn.BatchNorm3d,
    "torch.nn.BatchNorm3d": nn.BatchNorm3d,
    "torch.nn.modules.batchnorm.BatchNorm3d": nn.BatchNorm3d,
}

_DROPOUT_OPS: dict[str, type[nn.Module]] = {
    "Dropout": nn.Dropout,
    "torch.nn.Dropout": nn.Dropout,
    "torch.nn.modules.dropout.Dropout": nn.Dropout,
    "Dropout2d": nn.Dropout2d,
    "torch.nn.Dropout2d": nn.Dropout2d,
    "torch.nn.modules.dropout.Dropout2d": nn.Dropout2d,
    "Dropout3d": nn.Dropout3d,
    "torch.nn.Dropout3d": nn.Dropout3d,
    "torch.nn.modules.dropout.Dropout3d": nn.Dropout3d,
}

_NONLIN_OPS: dict[str, type[nn.Module]] = {
    "LeakyReLU": nn.LeakyReLU,
    "torch.nn.LeakyReLU": nn.LeakyReLU,
    "torch.nn.modules.activation.LeakyReLU": nn.LeakyReLU,
    "ReLU": nn.ReLU,
    "torch.nn.ReLU": nn.ReLU,
    "torch.nn.modules.activation.ReLU": nn.ReLU,
    "ELU": nn.ELU,
    "torch.nn.ELU": nn.ELU,
    "torch.nn.modules.activation.ELU": nn.ELU,
    "GELU": nn.GELU,
    "torch.nn.GELU": nn.GELU,
    "torch.nn.modules.activation.GELU": nn.GELU,
    "SiLU": nn.SiLU,
    "torch.nn.SiLU": nn.SiLU,
    "torch.nn.modules.activation.SiLU": nn.SiLU,
}


def _conv_dim(conv_op: type[nn.Module]) -> int:
    if conv_op is nn.Conv3d:
        return 3
    if conv_op is nn.Conv2d:
        return 2
    raise ValueError(f"Unsupported convolution operator: {conv_op!r}")


def _to_tuple(conv_op: type[nn.Module], value: int | list[int] | tuple[int, ...]) -> list[int]:
    if isinstance(value, int):
        return [int(value)] * _conv_dim(conv_op)
    result = [int(v) for v in value]
    if len(result) != _conv_dim(conv_op):
        raise ValueError(f"Expected {_conv_dim(conv_op)} spatial entries, got {value!r}.")
    return result


def _matching_convtransp(conv_op: type[nn.Module]) -> type[nn.Module]:
    if conv_op is nn.Conv3d:
        return nn.ConvTranspose3d
    if conv_op is nn.Conv2d:
        return nn.ConvTranspose2d
    raise ValueError(f"Unsupported convolution operator: {conv_op!r}")


class _DtypeSafeAvgPool3d(nn.AvgPool3d):
    """``nn.AvgPool3d`` that promotes ``fp16``/``bf16`` CPU inputs cleanly without altering state-dict keys."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "cpu" and x.dtype in (torch.float16, torch.bfloat16):
            return super().forward(x.float()).to(x.dtype)
        return super().forward(x)


class _DtypeSafeAvgPool2d(nn.AvgPool2d):
    """``nn.AvgPool2d`` that promotes ``fp16``/``bf16`` CPU inputs cleanly without altering state-dict keys."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "cpu" and x.dtype in (torch.float16, torch.bfloat16):
            return super().forward(x.float()).to(x.dtype)
        return super().forward(x)


def _matching_pool_op(conv_op: type[nn.Module], pool_type: str) -> type[nn.Module]:
    dim = _conv_dim(conv_op)
    if pool_type == "avg":
        return _DtypeSafeAvgPool3d if dim == 3 else _DtypeSafeAvgPool2d
    if pool_type == "max":
        return nn.MaxPool3d if dim == 3 else nn.MaxPool2d
    raise ValueError(f"Unsupported pool_type: {pool_type!r}")


def _prepare_nonlin_kwargs(nonlin: type[nn.Module] | None, nonlin_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    act_kwargs = {} if nonlin_kwargs is None else dict(nonlin_kwargs)
    if nonlin in (nn.LeakyReLU, nn.ReLU) and "inplace" not in act_kwargs:
        act_kwargs["inplace"] = True
    return act_kwargs


def _resolve_op(spec: Any, table: dict[str, type[nn.Module]], allow_none: bool = True) -> Any:
    if spec is None:
        if allow_none:
            return None
        raise ValueError("Required operator specification cannot be None.")
    if isinstance(spec, type) and issubclass(spec, nn.Module):
        return spec
    if isinstance(spec, str):
        if spec in table:
            return table[spec]
        short = spec.rsplit(".", 1)[-1]
        if short in table:
            return table[short]
    raise ValueError(f"Unsupported operator specification {spec!r}.")


class ConvDropoutNormReLU(nn.Module):
    """Atomic conv + optional dropout + optional norm + optional activation block.

    Registers both individual attributes (``conv``, ``norm``, ``nonlin``) and
    ``all_modules`` so state-dict keys match ``dynamic_network_architectures``
    1-for-1.
    """

    def __init__(
        self,
        conv_op: type[nn.Module],
        input_channels: int,
        output_channels: int,
        kernel_size: int | list[int] | tuple[int, ...],
        stride: int | list[int] | tuple[int, ...],
        conv_bias: bool = False,
        norm_op: type[nn.Module] | None = None,
        norm_op_kwargs: dict[str, Any] | None = None,
        dropout_op: type[nn.Module] | None = None,
        dropout_op_kwargs: dict[str, Any] | None = None,
        nonlin: type[nn.Module] | None = None,
        nonlin_kwargs: dict[str, Any] | None = None,
        nonlin_first: bool = False,
    ):
        super().__init__()
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        stride_list = _to_tuple(conv_op, stride)
        self.stride = stride_list
        kernel_list = _to_tuple(conv_op, kernel_size)

        norm_kwargs = {} if norm_op_kwargs is None else dict(norm_op_kwargs)
        drop_kwargs = {} if dropout_op_kwargs is None else dict(dropout_op_kwargs)
        act_kwargs = _prepare_nonlin_kwargs(nonlin, nonlin_kwargs)

        ops: list[nn.Module] = []
        self.conv = conv_op(
            self.input_channels,
            self.output_channels,
            kernel_list,
            stride_list,
            padding=[(k - 1) // 2 for k in kernel_list],
            dilation=1,
            bias=bool(conv_bias),
        )
        ops.append(self.conv)

        if dropout_op is not None:
            self.dropout = dropout_op(**drop_kwargs)
            ops.append(self.dropout)

        if norm_op is not None:
            self.norm = norm_op(self.output_channels, **norm_kwargs)
            ops.append(self.norm)

        if nonlin is not None:
            self.nonlin = nonlin(**act_kwargs)
            ops.append(self.nonlin)

        if nonlin_first and (norm_op is not None and nonlin is not None):
            ops[-1], ops[-2] = ops[-2], ops[-1]

        self.all_modules = nn.Sequential(*ops)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.all_modules(x)


class StackedConvBlocks(nn.Module):
    """Sequence of ``num_convs`` ``ConvDropoutNormReLU`` layers."""

    def __init__(
        self,
        num_convs: int,
        conv_op: type[nn.Module],
        input_channels: int,
        output_channels: int | list[int] | tuple[int, ...],
        kernel_size: int | list[int] | tuple[int, ...],
        initial_stride: int | list[int] | tuple[int, ...],
        conv_bias: bool = False,
        norm_op: type[nn.Module] | None = None,
        norm_op_kwargs: dict[str, Any] | None = None,
        dropout_op: type[nn.Module] | None = None,
        dropout_op_kwargs: dict[str, Any] | None = None,
        nonlin: type[nn.Module] | None = None,
        nonlin_kwargs: dict[str, Any] | None = None,
        nonlin_first: bool = False,
    ):
        super().__init__()
        if num_convs < 1:
            raise ValueError("num_convs must be >= 1.")
        if not isinstance(output_channels, (tuple, list)):
            out_list = [int(output_channels)] * num_convs
        else:
            out_list = [int(c) for c in output_channels]
        if len(out_list) != num_convs:
            raise ValueError("output_channels length must match num_convs.")

        blocks = [
            ConvDropoutNormReLU(
                conv_op,
                input_channels,
                out_list[0],
                kernel_size,
                initial_stride,
                conv_bias,
                norm_op,
                norm_op_kwargs,
                dropout_op,
                dropout_op_kwargs,
                nonlin,
                nonlin_kwargs,
                nonlin_first,
            )
        ]
        for idx in range(1, num_convs):
            blocks.append(
                ConvDropoutNormReLU(
                    conv_op,
                    out_list[idx - 1],
                    out_list[idx],
                    kernel_size,
                    1,
                    conv_bias,
                    norm_op,
                    norm_op_kwargs,
                    dropout_op,
                    dropout_op_kwargs,
                    nonlin,
                    nonlin_kwargs,
                    nonlin_first,
                )
            )
        self.convs = nn.Sequential(*blocks)
        self.output_channels = out_list[-1]
        self.initial_stride = _to_tuple(conv_op, initial_stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class PlainConvEncoder(nn.Module):
    """Multi-stage plain convolutional encoder matching ``PlainConvEncoder``."""

    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: int | list[int] | tuple[int, ...],
        conv_op: type[nn.Module],
        kernel_sizes: int | list[Any] | tuple[Any, ...],
        strides: int | list[Any] | tuple[Any, ...],
        n_conv_per_stage: int | list[int] | tuple[int, ...],
        conv_bias: bool = False,
        norm_op: type[nn.Module] | None = None,
        norm_op_kwargs: dict[str, Any] | None = None,
        dropout_op: type[nn.Module] | None = None,
        dropout_op_kwargs: dict[str, Any] | None = None,
        nonlin: type[nn.Module] | None = None,
        nonlin_kwargs: dict[str, Any] | None = None,
        return_skips: bool = False,
        nonlin_first: bool = False,
        pool: str = "conv",
    ):
        super().__init__()
        kernels = [kernel_sizes] * n_stages if isinstance(kernel_sizes, int) else list(kernel_sizes)
        features = (
            [int(features_per_stage)] * n_stages
            if isinstance(features_per_stage, int)
            else [int(f) for f in features_per_stage]
        )
        n_convs = (
            [int(n_conv_per_stage)] * n_stages
            if isinstance(n_conv_per_stage, int)
            else [int(n) for n in n_conv_per_stage]
        )
        stride_list = [strides] * n_stages if isinstance(strides, int) else list(strides)

        if not (len(kernels) == len(features) == len(n_convs) == len(stride_list) == n_stages):
            raise ValueError("PlainConvEncoder stage parameter lists must all have length n_stages.")

        stages: list[nn.Module] = []
        in_ch = int(input_channels)
        for s in range(n_stages):
            stage_modules: list[nn.Module] = []
            if pool in ("max", "avg"):
                st = _to_tuple(conv_op, stride_list[s])
                if any(v != 1 for v in st):
                    pool_cls = _matching_pool_op(conv_op, pool)
                    stage_modules.append(pool_cls(kernel_size=stride_list[s], stride=stride_list[s]))
                conv_stride: Any = 1
            elif pool == "conv":
                conv_stride = stride_list[s]
            else:
                raise ValueError(f"Unsupported pool mode: {pool!r}")

            stage_modules.append(
                StackedConvBlocks(
                    n_convs[s],
                    conv_op,
                    in_ch,
                    features[s],
                    kernels[s],
                    conv_stride,
                    conv_bias,
                    norm_op,
                    norm_op_kwargs,
                    dropout_op,
                    dropout_op_kwargs,
                    nonlin,
                    nonlin_kwargs,
                    nonlin_first,
                )
            )
            stages.append(nn.Sequential(*stage_modules))
            in_ch = features[s]

        self.stages = nn.Sequential(*stages)
        self.output_channels = features
        self.strides = [_to_tuple(conv_op, st) for st in stride_list]
        self.return_skips = bool(return_skips)

        self.conv_op = conv_op
        self.norm_op = norm_op
        self.norm_op_kwargs = norm_op_kwargs
        self.nonlin = nonlin
        self.nonlin_kwargs = nonlin_kwargs
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.conv_bias = conv_bias
        self.kernel_sizes = kernels

    def forward(self, x: torch.Tensor) -> list[torch.Tensor] | torch.Tensor:
        skips: list[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips if self.return_skips else skips[-1]


class BasicBlockD(nn.Module):
    """ResNet-D basic residual block matching ``BasicBlockD``."""

    def __init__(
        self,
        conv_op: type[nn.Module],
        input_channels: int,
        output_channels: int,
        kernel_size: int | list[int] | tuple[int, ...],
        stride: int | list[int] | tuple[int, ...],
        conv_bias: bool = False,
        norm_op: type[nn.Module] | None = None,
        norm_op_kwargs: dict[str, Any] | None = None,
        dropout_op: type[nn.Module] | None = None,
        dropout_op_kwargs: dict[str, Any] | None = None,
        nonlin: type[nn.Module] | None = None,
        nonlin_kwargs: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        stride_list = _to_tuple(conv_op, stride)
        self.stride = stride_list
        kernel_list = _to_tuple(conv_op, kernel_size)
        act_kwargs = _prepare_nonlin_kwargs(nonlin, nonlin_kwargs)

        self.conv1 = ConvDropoutNormReLU(
            conv_op,
            self.input_channels,
            self.output_channels,
            kernel_list,
            stride_list,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            dropout_op,
            dropout_op_kwargs,
            nonlin,
            nonlin_kwargs,
        )
        self.conv2 = ConvDropoutNormReLU(
            conv_op,
            self.output_channels,
            self.output_channels,
            kernel_list,
            1,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            None,
            None,
            None,
            None,
        )
        self.nonlin2 = nonlin(**act_kwargs) if nonlin is not None else nn.Identity()

        has_stride = any(v != 1 for v in stride_list)
        requires_projection = self.input_channels != self.output_channels
        if has_stride or requires_projection:
            ops: list[nn.Module] = []
            if has_stride:
                ops.append(_matching_pool_op(conv_op, "avg")(stride_list, stride_list))
            if requires_projection:
                ops.append(
                    ConvDropoutNormReLU(
                        conv_op,
                        self.input_channels,
                        self.output_channels,
                        1,
                        1,
                        False,
                        norm_op,
                        norm_op_kwargs,
                        None,
                        None,
                        None,
                        None,
                    )
                )
            self.skip: nn.Module | None = nn.Sequential(*ops)
        else:
            self.skip = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x) if self.skip is not None else x
        out = self.conv2(self.conv1(x))
        if torch.is_grad_enabled() and (out.requires_grad or residual.requires_grad):
            out = out + residual
        else:
            out.add_(residual)
        return self.nonlin2(out)


class BottleneckD(nn.Module):
    """ResNet-D bottleneck residual block matching ``BottleneckD``."""

    def __init__(
        self,
        conv_op: type[nn.Module],
        input_channels: int,
        bottleneck_channels: int,
        output_channels: int,
        kernel_size: int | list[int] | tuple[int, ...],
        stride: int | list[int] | tuple[int, ...],
        conv_bias: bool = False,
        norm_op: type[nn.Module] | None = None,
        norm_op_kwargs: dict[str, Any] | None = None,
        dropout_op: type[nn.Module] | None = None,
        dropout_op_kwargs: dict[str, Any] | None = None,
        nonlin: type[nn.Module] | None = None,
        nonlin_kwargs: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.input_channels = int(input_channels)
        self.bottleneck_channels = int(bottleneck_channels)
        self.output_channels = int(output_channels)
        stride_list = _to_tuple(conv_op, stride)
        self.stride = stride_list
        kernel_list = _to_tuple(conv_op, kernel_size)
        act_kwargs = _prepare_nonlin_kwargs(nonlin, nonlin_kwargs)

        self.conv1 = ConvDropoutNormReLU(
            conv_op,
            self.input_channels,
            self.bottleneck_channels,
            1,
            1,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            None,
            None,
            nonlin,
            act_kwargs,
        )
        self.conv2 = ConvDropoutNormReLU(
            conv_op,
            self.bottleneck_channels,
            self.bottleneck_channels,
            kernel_list,
            stride_list,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            dropout_op,
            dropout_op_kwargs,
            nonlin,
            act_kwargs,
        )
        self.conv3 = ConvDropoutNormReLU(
            conv_op,
            self.bottleneck_channels,
            self.output_channels,
            1,
            1,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            None,
            None,
            None,
            None,
        )
        self.nonlin3 = nonlin(**act_kwargs) if nonlin is not None else nn.Identity()

        has_stride = any(v != 1 for v in stride_list)
        requires_projection = self.input_channels != self.output_channels
        if has_stride or requires_projection:
            ops: list[nn.Module] = []
            if has_stride:
                ops.append(_matching_pool_op(conv_op, "avg")(stride_list, stride_list))
            if requires_projection:
                ops.append(
                    ConvDropoutNormReLU(
                        conv_op,
                        self.input_channels,
                        self.output_channels,
                        1,
                        1,
                        False,
                        norm_op,
                        norm_op_kwargs,
                        None,
                        None,
                        None,
                        None,
                    )
                )
            self.skip: nn.Module | None = nn.Sequential(*ops)
        else:
            self.skip = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x) if self.skip is not None else x
        out = self.conv3(self.conv2(self.conv1(x)))
        if torch.is_grad_enabled() and (out.requires_grad or residual.requires_grad):
            out = out + residual
        else:
            out.add_(residual)
        return self.nonlin3(out)


class StackedResidualBlocks(nn.Module):
    """Sequence of ``BasicBlockD`` or ``BottleneckD`` residual blocks matching ``StackedResidualBlocks``."""

    def __init__(
        self,
        n_blocks: int,
        conv_op: type[nn.Module],
        input_channels: int,
        output_channels: int | list[int] | tuple[int, ...],
        kernel_size: int | list[int] | tuple[int, ...],
        initial_stride: int | list[int] | tuple[int, ...],
        conv_bias: bool = False,
        norm_op: type[nn.Module] | None = None,
        norm_op_kwargs: dict[str, Any] | None = None,
        dropout_op: type[nn.Module] | None = None,
        dropout_op_kwargs: dict[str, Any] | None = None,
        nonlin: type[nn.Module] | None = None,
        nonlin_kwargs: dict[str, Any] | None = None,
        block: type[nn.Module] = BasicBlockD,
        bottleneck_channels: int | list[int] | tuple[int, ...] | None = None,
    ):
        super().__init__()
        if n_blocks < 1:
            raise ValueError("n_blocks must be >= 1.")
        out_list = (
            [int(output_channels)] * n_blocks
            if not isinstance(output_channels, (tuple, list))
            else [int(c) for c in output_channels]
        )
        if block is BottleneckD:
            if bottleneck_channels is None:
                btl_list = [max(1, c // 4) for c in out_list]
            elif not isinstance(bottleneck_channels, (tuple, list)):
                btl_list = [int(bottleneck_channels)] * n_blocks
            else:
                btl_list = [int(c) for c in bottleneck_channels]
            blocks: list[nn.Module] = [
                BottleneckD(
                    conv_op,
                    input_channels,
                    btl_list[0],
                    out_list[0],
                    kernel_size,
                    initial_stride,
                    conv_bias,
                    norm_op,
                    norm_op_kwargs,
                    dropout_op,
                    dropout_op_kwargs,
                    nonlin,
                    nonlin_kwargs,
                )
            ]
            for idx in range(1, n_blocks):
                blocks.append(
                    BottleneckD(
                        conv_op,
                        out_list[idx - 1],
                        btl_list[idx],
                        out_list[idx],
                        kernel_size,
                        1,
                        conv_bias,
                        norm_op,
                        norm_op_kwargs,
                        dropout_op,
                        dropout_op_kwargs,
                        nonlin,
                        nonlin_kwargs,
                    )
                )
        else:
            blocks = [
                BasicBlockD(
                    conv_op,
                    input_channels,
                    out_list[0],
                    kernel_size,
                    initial_stride,
                    conv_bias,
                    norm_op,
                    norm_op_kwargs,
                    dropout_op,
                    dropout_op_kwargs,
                    nonlin,
                    nonlin_kwargs,
                )
            ]
            for idx in range(1, n_blocks):
                blocks.append(
                    BasicBlockD(
                        conv_op,
                        out_list[idx - 1],
                        out_list[idx],
                        kernel_size,
                        1,
                        conv_bias,
                        norm_op,
                        norm_op_kwargs,
                        dropout_op,
                        dropout_op_kwargs,
                        nonlin,
                        nonlin_kwargs,
                    )
                )
        self.blocks = nn.Sequential(*blocks)
        self.initial_stride = _to_tuple(conv_op, initial_stride)
        self.output_channels = out_list[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class ResidualEncoder(nn.Module):
    """Multi-stage ResNet-D encoder matching ``ResidualEncoder``."""

    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: int | list[int] | tuple[int, ...],
        conv_op: type[nn.Module],
        kernel_sizes: int | list[Any] | tuple[Any, ...],
        strides: int | list[Any] | tuple[Any, ...],
        n_blocks_per_stage: int | list[int] | tuple[int, ...],
        conv_bias: bool = False,
        norm_op: type[nn.Module] | None = None,
        norm_op_kwargs: dict[str, Any] | None = None,
        dropout_op: type[nn.Module] | None = None,
        dropout_op_kwargs: dict[str, Any] | None = None,
        nonlin: type[nn.Module] | None = None,
        nonlin_kwargs: dict[str, Any] | None = None,
        return_skips: bool = False,
        disable_default_stem: bool = False,
        stem_channels: int | None = None,
        pool_type: str = "conv",
        block: type[nn.Module] = BasicBlockD,
        bottleneck_channels: int | list[int] | tuple[int, ...] | None = None,
    ):
        super().__init__()
        kernels = [kernel_sizes] * n_stages if isinstance(kernel_sizes, int) else list(kernel_sizes)
        features = (
            [int(features_per_stage)] * n_stages
            if isinstance(features_per_stage, int)
            else [int(f) for f in features_per_stage]
        )
        n_blocks = (
            [int(n_blocks_per_stage)] * n_stages
            if isinstance(n_blocks_per_stage, int)
            else [int(n) for n in n_blocks_per_stage]
        )
        stride_list = [strides] * n_stages if isinstance(strides, int) else list(strides)
        if bottleneck_channels is None:
            btl_per_stage: list[int | None] = [None] * n_stages
        elif isinstance(bottleneck_channels, int):
            btl_per_stage = [int(bottleneck_channels)] * n_stages
        else:
            btl_per_stage = [None if b is None else int(b) for b in bottleneck_channels]

        if not (len(kernels) == len(features) == len(n_blocks) == len(stride_list) == len(btl_per_stage) == n_stages):
            raise ValueError("ResidualEncoder stage parameter lists must all have length n_stages.")

        pool_op = _matching_pool_op(conv_op, pool_type) if pool_type != "conv" else None

        in_ch = int(input_channels)
        if not disable_default_stem:
            stem_ch = features[0] if stem_channels is None else int(stem_channels)
            self.stem: nn.Module | None = StackedConvBlocks(
                1,
                conv_op,
                in_ch,
                stem_ch,
                kernels[0],
                1,
                conv_bias,
                norm_op,
                norm_op_kwargs,
                dropout_op,
                dropout_op_kwargs,
                nonlin,
                nonlin_kwargs,
            )
            in_ch = stem_ch
        else:
            self.stem = None

        stages: list[nn.Module] = []
        for s in range(n_stages):
            stride_for_conv: Any = stride_list[s] if pool_op is None else 1
            stage: nn.Module = StackedResidualBlocks(
                n_blocks[s],
                conv_op,
                in_ch,
                features[s],
                kernels[s],
                stride_for_conv,
                conv_bias,
                norm_op,
                norm_op_kwargs,
                dropout_op,
                dropout_op_kwargs,
                nonlin,
                nonlin_kwargs,
                block=block,
                bottleneck_channels=btl_per_stage[s],
            )
            if pool_op is not None:
                stage = nn.Sequential(pool_op(stride_list[s]), stage)
            stages.append(stage)
            in_ch = features[s]

        self.stages = nn.Sequential(*stages)
        self.output_channels = features
        self.strides = [_to_tuple(conv_op, st) for st in stride_list]
        self.return_skips = bool(return_skips)

        self.conv_op = conv_op
        self.norm_op = norm_op
        self.norm_op_kwargs = norm_op_kwargs
        self.nonlin = nonlin
        self.nonlin_kwargs = nonlin_kwargs
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.conv_bias = conv_bias
        self.kernel_sizes = kernels

    def forward(self, x: torch.Tensor) -> list[torch.Tensor] | torch.Tensor:
        if self.stem is not None:
            x = self.stem(x)
        skips: list[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips if self.return_skips else skips[-1]


class UNetDecoder(nn.Module):
    """U-Net decoder matching ``dynamic_network_architectures.building_blocks.unet_decoder.UNetDecoder``."""

    def __init__(
        self,
        encoder: PlainConvEncoder | ResidualEncoder,
        num_classes: int,
        n_conv_per_stage: int | list[int] | tuple[int, ...],
        deep_supervision: bool = False,
        nonlin_first: bool = False,
        norm_op: type[nn.Module] | None = None,
        norm_op_kwargs: dict[str, Any] | None = None,
        dropout_op: type[nn.Module] | None = None,
        dropout_op_kwargs: dict[str, Any] | None = None,
        nonlin: type[nn.Module] | None = None,
        nonlin_kwargs: dict[str, Any] | None = None,
        conv_bias: bool | None = None,
    ):
        super().__init__()
        self.deep_supervision = bool(deep_supervision)
        # Upstream UNetDecoder stores self.encoder = encoder, exposing decoder.encoder.* keys.
        self.encoder = encoder
        self.num_classes = int(num_classes)
        n_stages_encoder = len(encoder.output_channels)
        n_convs = (
            [int(n_conv_per_stage)] * (n_stages_encoder - 1)
            if isinstance(n_conv_per_stage, int)
            else [int(n) for n in n_conv_per_stage]
        )
        if len(n_convs) != n_stages_encoder - 1:
            raise ValueError(
                f"n_conv_per_stage_decoder must have {n_stages_encoder - 1} entries, got {len(n_convs)}."
            )

        transpconv_op = _matching_convtransp(encoder.conv_op)
        use_bias = encoder.conv_bias if conv_bias is None else conv_bias
        use_norm = encoder.norm_op if norm_op is None else norm_op
        use_norm_kwargs = encoder.norm_op_kwargs if norm_op_kwargs is None else norm_op_kwargs
        use_drop = encoder.dropout_op if dropout_op is None else dropout_op
        use_drop_kwargs = encoder.dropout_op_kwargs if dropout_op_kwargs is None else dropout_op_kwargs
        use_nonlin = encoder.nonlin if nonlin is None else nonlin
        use_nonlin_kwargs = encoder.nonlin_kwargs if nonlin_kwargs is None else nonlin_kwargs

        stages: list[nn.Module] = []
        transpconvs: list[nn.Module] = []
        seg_layers: list[nn.Module] = []
        for s in range(1, n_stages_encoder):
            in_below = encoder.output_channels[-s]
            in_skip = encoder.output_channels[-(s + 1)]
            stride_tc = encoder.strides[-s]
            transpconvs.append(
                transpconv_op(in_below, in_skip, stride_tc, stride_tc, bias=bool(use_bias))
            )
            stages.append(
                StackedConvBlocks(
                    n_convs[s - 1],
                    encoder.conv_op,
                    2 * in_skip,
                    in_skip,
                    encoder.kernel_sizes[-(s + 1)],
                    1,
                    bool(use_bias),
                    use_norm,
                    use_norm_kwargs,
                    use_drop,
                    use_drop_kwargs,
                    use_nonlin,
                    use_nonlin_kwargs,
                    nonlin_first,
                )
            )
            seg_layers.append(encoder.conv_op(in_skip, self.num_classes, 1, 1, 0, bias=True))

        self.stages = nn.ModuleList(stages)
        self.transpconvs = nn.ModuleList(transpconvs)
        self.seg_layers = nn.ModuleList(seg_layers)

    def forward(self, skips: list[torch.Tensor]) -> torch.Tensor | list[torch.Tensor]:
        lres_input = skips[-1]
        seg_outputs: list[torch.Tensor] = []
        last_stage = len(self.stages) - 1
        for s in range(len(self.stages)):
            x = self.transpconvs[s](lres_input)
            x = torch.cat((x, skips[-(s + 2)]), dim=1)
            x = self.stages[s](x)
            if self.deep_supervision:
                seg_outputs.append(self.seg_layers[s](x))
            elif s == last_stage:
                seg_outputs.append(self.seg_layers[-1](x))
            lres_input = x

        seg_outputs = seg_outputs[::-1]
        return seg_outputs if self.deep_supervision else seg_outputs[0]


class PlainConvUNet(nn.Module):
    """Pure-PyTorch ``PlainConvUNet`` state-dict compatible with ``dynamic_network_architectures``."""

    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: int | list[int] | tuple[int, ...],
        conv_op: type[nn.Module] | str,
        kernel_sizes: int | list[Any] | tuple[Any, ...],
        strides: int | list[Any] | tuple[Any, ...],
        n_conv_per_stage: int | list[int] | tuple[int, ...],
        num_classes: int,
        n_conv_per_stage_decoder: int | list[int] | tuple[int, ...],
        conv_bias: bool = False,
        norm_op: type[nn.Module] | str | None = None,
        norm_op_kwargs: dict[str, Any] | None = None,
        dropout_op: type[nn.Module] | str | None = None,
        dropout_op_kwargs: dict[str, Any] | None = None,
        nonlin: type[nn.Module] | str | None = None,
        nonlin_kwargs: dict[str, Any] | None = None,
        deep_supervision: bool = False,
        nonlin_first: bool = False,
    ):
        super().__init__()
        resolved_conv = _resolve_op(conv_op, _CONV_OPS, allow_none=False)
        resolved_norm = _resolve_op(norm_op, _NORM_OPS, allow_none=True)
        resolved_drop = _resolve_op(dropout_op, _DROPOUT_OPS, allow_none=True)
        resolved_nonlin = _resolve_op(nonlin, _NONLIN_OPS, allow_none=True)

        self.encoder = PlainConvEncoder(
            input_channels=input_channels,
            n_stages=n_stages,
            features_per_stage=features_per_stage,
            conv_op=resolved_conv,
            kernel_sizes=kernel_sizes,
            strides=strides,
            n_conv_per_stage=n_conv_per_stage,
            conv_bias=conv_bias,
            norm_op=resolved_norm,
            norm_op_kwargs=norm_op_kwargs,
            dropout_op=resolved_drop,
            dropout_op_kwargs=dropout_op_kwargs,
            nonlin=resolved_nonlin,
            nonlin_kwargs=nonlin_kwargs,
            return_skips=True,
            nonlin_first=nonlin_first,
        )
        self.decoder = UNetDecoder(
            self.encoder,
            num_classes=num_classes,
            n_conv_per_stage=n_conv_per_stage_decoder,
            deep_supervision=deep_supervision,
            nonlin_first=nonlin_first,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        skips = self.encoder(x)
        return self.decoder(skips)


class ResidualEncoderUNet(nn.Module):
    """Pure-PyTorch ``ResidualEncoderUNet`` compatible with ``nnUNetResEncUNet*`` plans."""

    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: int | list[int] | tuple[int, ...],
        conv_op: type[nn.Module] | str,
        kernel_sizes: int | list[Any] | tuple[Any, ...],
        strides: int | list[Any] | tuple[Any, ...],
        n_blocks_per_stage: int | list[int] | tuple[int, ...],
        num_classes: int,
        n_conv_per_stage_decoder: int | list[int] | tuple[int, ...],
        conv_bias: bool = False,
        norm_op: type[nn.Module] | str | None = None,
        norm_op_kwargs: dict[str, Any] | None = None,
        dropout_op: type[nn.Module] | str | None = None,
        dropout_op_kwargs: dict[str, Any] | None = None,
        nonlin: type[nn.Module] | str | None = None,
        nonlin_kwargs: dict[str, Any] | None = None,
        deep_supervision: bool = False,
        stem_channels: int | None = None,
        block: type[nn.Module] | str = BasicBlockD,
        bottleneck_channels: int | list[int] | tuple[int, ...] | None = None,
    ):
        super().__init__()
        resolved_conv = _resolve_op(conv_op, _CONV_OPS, allow_none=False)
        resolved_norm = _resolve_op(norm_op, _NORM_OPS, allow_none=True)
        resolved_drop = _resolve_op(dropout_op, _DROPOUT_OPS, allow_none=True)
        resolved_nonlin = _resolve_op(nonlin, _NONLIN_OPS, allow_none=True)
        if block is BasicBlockD or block is BottleneckD:
            resolved_block = block
        elif isinstance(block, str) and block.rsplit(".", 1)[-1] == "BottleneckD":
            resolved_block = BottleneckD
        elif isinstance(block, str) and block.rsplit(".", 1)[-1] == "BasicBlockD":
            resolved_block = BasicBlockD
        else:
            raise ValueError(f"Unsupported residual block specification: {block!r}")

        self.encoder = ResidualEncoder(
            input_channels=input_channels,
            n_stages=n_stages,
            features_per_stage=features_per_stage,
            conv_op=resolved_conv,
            kernel_sizes=kernel_sizes,
            strides=strides,
            n_blocks_per_stage=n_blocks_per_stage,
            conv_bias=conv_bias,
            norm_op=resolved_norm,
            norm_op_kwargs=norm_op_kwargs,
            dropout_op=resolved_drop,
            dropout_op_kwargs=dropout_op_kwargs,
            nonlin=resolved_nonlin,
            nonlin_kwargs=nonlin_kwargs,
            return_skips=True,
            disable_default_stem=False,
            stem_channels=stem_channels,
            block=resolved_block,
            bottleneck_channels=bottleneck_channels,
        )
        self.decoder = UNetDecoder(
            self.encoder,
            num_classes=num_classes,
            n_conv_per_stage=n_conv_per_stage_decoder,
            deep_supervision=deep_supervision,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        skips = self.encoder(x)
        return self.decoder(skips)


def infer_channels_and_classes(dataset_json: dict[str, Any] | None) -> tuple[int, int]:
    """Extract ``(input_channels, num_classes)`` from a SIAM/nnU-Net ``dataset.json``."""
    if not dataset_json:
        return 1, 18
    channels = dataset_json.get("channel_names") or dataset_json.get("modality") or {"0": "T1"}
    labels = dataset_json.get("labels")
    if not labels:
        raise ValueError("dataset.json must define a non-empty 'labels' mapping.")
    max_label = max(int(v) if not isinstance(v, (list, tuple)) else max(int(x) for x in v) for v in labels.values())
    num_classes = max(len(labels), max_label + 1)
    return max(1, len(channels)), num_classes


def build_siam_network_from_plans(
    plans: dict[str, Any],
    dataset_json: dict[str, Any] | None = None,
    configuration: str = "3d_fullres",
    deep_supervision: bool = False,
) -> nn.Module:
    """Build a pure-PyTorch SIAM U-Net directly from ``plans.json``."""
    configs = plans.get("configurations")
    if not isinstance(configs, dict) or configuration not in configs:
        raise ValueError(f"plans.json does not contain configuration {configuration!r}.")
    arch = configs[configuration].get("architecture")
    if not isinstance(arch, dict) or "arch_kwargs" not in arch:
        raise ValueError(f"plans.json configuration {configuration!r} is missing 'architecture.arch_kwargs'.")

    class_name = str(arch.get("network_class_name", "PlainConvUNet"))
    short_name = class_name.rsplit(".", 1)[-1]
    kwargs = dict(arch["arch_kwargs"])
    input_channels, num_classes = infer_channels_and_classes(dataset_json)

    if short_name == "PlainConvUNet":
        return PlainConvUNet(
            input_channels=input_channels,
            num_classes=num_classes,
            deep_supervision=deep_supervision,
            **kwargs,
        )
    if short_name == "ResidualEncoderUNet":
        if kwargs.get("block") is None:
            kwargs.pop("block", None)
        return ResidualEncoderUNet(
            input_channels=input_channels,
            num_classes=num_classes,
            deep_supervision=deep_supervision,
            **kwargs,
        )
    raise ValueError(f"Unsupported SIAM network_class_name {class_name!r}.")


def load_siam_checkpoint_weights(network: nn.Module, checkpoint_or_state_dict: dict[str, Any]) -> nn.Module:
    """Validate and load a SIAM checkpoint into ``network`` with ``strict=True``.

    Handles wrapper prefixes (``_orig_mod.``, ``module.``), ``decoder.encoder.*``
    submodule aliases, and unused intermediate deep-supervision ``seg_layers``
    heads while strictly requiring every active encoder, decoder, transposed
    convolution, normalization, and output head tensor to match.
    """
    raw_state = (
        checkpoint_or_state_dict["network_weights"]
        if "network_weights" in checkpoint_or_state_dict
        and isinstance(checkpoint_or_state_dict["network_weights"], dict)
        else checkpoint_or_state_dict
    )
    if not isinstance(raw_state, dict) or not raw_state:
        raise ValueError("SIAM checkpoint contains no network_weights dictionary.")

    state = dict(raw_state)
    for prefix in ("_orig_mod.", "module."):
        if all(k.startswith(prefix) for k in state):
            state = {k[len(prefix) :]: v for k, v in state.items()}

    expected = network.state_dict()

    # Mirror encoder.* -> decoder.encoder.* only when the checkpoint omitted shared aliases.
    for key in list(expected.keys()):
        if key not in state and key.startswith("decoder.encoder."):
            source_key = key[len("decoder.") :]
            if source_key in state:
                state[key] = state[source_key]

    # Mirror .conv/.norm -> .all_modules.<idx> (or vice versa) only when a stripped checkpoint omitted one alias.
    if set(state.keys()) != set(expected.keys()):
        for name, module in network.named_modules():
            if isinstance(module, ConvDropoutNormReLU):
                prefix = f"{name}." if name else ""
                sub_pairs: list[tuple[str, str]] = []
                idx = 0
                sub_pairs.append((f"{prefix}conv.", f"{prefix}all_modules.{idx}."))
                idx += 1
                if hasattr(module, "dropout"):
                    idx += 1
                if hasattr(module, "norm"):
                    norm_idx = idx
                    if hasattr(module, "nonlin") and module.all_modules[idx] is getattr(module, "nonlin"):
                        norm_idx = idx + 1
                    sub_pairs.append((f"{prefix}norm.", f"{prefix}all_modules.{norm_idx}."))
                for left, right in sub_pairs:
                    for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                        kl, kr = left + suffix, right + suffix
                        if kl in expected and kr in expected:
                            if kl in state and kr not in state:
                                state[kr] = state[kl]
                            elif kr in state and kl not in state:
                                state[kl] = state[kr]

    # Handle unused intermediate deep-supervision seg_layers (indices < last) when deep_supervision=False.
    decoder = getattr(network, "decoder", None)
    if decoder is not None and not getattr(decoder, "deep_supervision", False):
        num_seg = len(getattr(decoder, "seg_layers", ()))
        unused_prefixes = tuple(f"decoder.seg_layers.{i}." for i in range(max(0, num_seg - 1)))
        if unused_prefixes:
            for key in list(state.keys()):
                if key.startswith(unused_prefixes) and key not in expected:
                    del state[key]
            for key, tensor in expected.items():
                if key.startswith(unused_prefixes) and key not in state:
                    state[key] = tensor

    network.load_state_dict(state, strict=True)
    return network
