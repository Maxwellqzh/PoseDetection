"""Simple_Base pose networks with their original heatmap decoder."""
import torch.nn as nn
import brevitas.nn as qnn
from brevitas.quant import Int8ActPerTensorFloat
from settings import Quantization

from .simcc import LightPoseSimCC


def prepare_qat(model, quantization=Quantization()):
    """Quantize weights and convolution inputs while preserving branches and shared layers."""
    replacements = {}
    first_conv = next(layer for layer in model.modules() if isinstance(layer, nn.Conv2d))
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if isinstance(parent, LightPoseSimCC) and isinstance(layer, nn.Linear):
                linear = qnn.QuantLinear(layer.in_features, layer.out_features, bias=layer.bias is not None,
                                         weight_bit_width=quantization.simcc_weight_bits,
                                         input_quant=Int8ActPerTensorFloat,
                                         input_bit_width=quantization.simcc_activation_bits)
                linear.weight = layer.weight
                if layer.bias is not None:
                    linear.bias = layer.bias
                setattr(parent, name, linear)
                continue
            if not isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                continue
            if layer not in replacements:
                head = isinstance(parent, LightPoseSimCC) and name in ("joints", "lateral")
                activation_bits = quantization.simcc_activation_bits if head else quantization.activation_bits
                options = dict(stride=layer.stride, padding=layer.padding, groups=layer.groups,
                               dilation=layer.dilation, bias=layer.bias is not None,
                               weight_bit_width=quantization.simcc_weight_bits if head else quantization.weight_bits,
                               input_quant=Int8ActPerTensorFloat,
                               input_bit_width=quantization.input_bits if layer is first_conv else activation_bits)
                constructor = qnn.QuantConv2d
                if isinstance(layer, nn.ConvTranspose2d):
                    constructor = qnn.QuantConvTranspose2d
                    options["output_padding"] = layer.output_padding
                quant = constructor(layer.in_channels, layer.out_channels, layer.kernel_size, **options)
                quant.weight = layer.weight
                if layer.bias is not None:
                    quant.bias = layer.bias
                replacements[layer] = quant
            setattr(parent, name, replacements[layer])
    return model


def build_model(name, quantization=Quantization(), input_size=(160, 128), fuse_stride16=False, quantized=True, simcc_head="legacy", output_stride=32):
    if name != "lightpose_simcc":
        raise ValueError(f"Unsupported model: {name}")
    model = LightPoseSimCC(quantization, input_size, fuse_stride16, simcc_head, output_stride=output_stride)
    return prepare_qat(model, quantization) if quantized else model
from .lightpose import LightPose
