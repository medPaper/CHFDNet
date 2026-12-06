from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import C2PSA, SPPF, Concat, Conv, Detect
from ultralytics.nn.tasks import BaseModel, DetectionModel
from ultralytics.utils import YAML
from ultralytics.utils.ops import make_divisible
from ultralytics.utils.torch_utils import initialize_weights

from chfdnet_modules import FeatureBridge, MacroFormer, MicroFormer


MODEL_CONFIG = Path(__file__).with_suffix(".yaml")

MODULES = {
    "Conv": Conv,
    "MicroFormer": MicroFormer,
    "MacroFormer": MacroFormer,
    "SPPF": SPPF,
    "C2PSA": C2PSA,
    "nn.Upsample": nn.Upsample,
    "Concat": Concat,
    "FeatureBridge": FeatureBridge,
    "Detect": Detect,
}


def build_layers(config, input_channels):
    depth, width, max_channels = config["scales"][config["scale"]]
    layers, channels, saved = [], [], set()

    for index, (sources, repeats, name, args) in enumerate(config["backbone"] + config["head"]):
        module = MODULES[name]
        inputs = [sources] if isinstance(sources, int) else sources
        widths = [channels[source] if index else input_channels for source in inputs]
        repeats = max(round(repeats * depth), 1)
        output_channels = widths[0]

        if module in (Conv, MicroFormer, MacroFormer, SPPF, C2PSA):
            output_channels = make_divisible(min(args[0], max_channels) * width, 8)
            if module in (MicroFormer, MacroFormer, C2PSA):
                layer = module(widths[0], output_channels, repeats, *args[1:])
            else:
                layer = module(widths[0], output_channels, *args[1:])
        elif module is Concat:
            output_channels = sum(widths)
            layer = module(*args)
        elif module is FeatureBridge:
            if len(widths) != 2 or widths[0] != widths[1]:
                raise ValueError("Invalid configuration.")
            layer = module(output_channels, *args)
        elif module is Detect:
            layer = module(config["nc"], config["reg_max"], config["end2end"], tuple(widths))
        else:
            layer = module(*args)

        layer.i = index
        layer.f = sources
        layer.type = name
        layer.np = sum(parameter.numel() for parameter in layer.parameters())
        layers.append(layer)
        channels.append(output_channels)
        saved.update(source % index for source in inputs if source != -1)

    return nn.Sequential(*layers), sorted(saved)


class CHFDNet(DetectionModel):
    def __init__(self, cfg=MODEL_CONFIG, ch=3, nc=2, verbose=True):
        BaseModel.__init__(self)
        self.yaml = deepcopy(cfg) if isinstance(cfg, dict) else YAML.load(cfg)
        if self.yaml["nc"] != 2 or nc != 2:
            raise ValueError("Invalid configuration.")

        self.yaml["channels"] = ch
        self.names = {0: "Intertrochanteric Fracture", 1: "Femoral Neck Fracture"}
        self.inplace = True
        self.model, self.save = build_layers(self.yaml, ch)

        head = self.model[-1]
        head.inplace = self.inplace
        self.model.eval()
        head.training = True
        with torch.no_grad():
            features = self.forward(torch.zeros(1, ch, 256, 256))["feats"]
        head.stride = torch.tensor([256 / feature.shape[-2] for feature in features])
        self.stride = head.stride
        self.model.train()
        head.bias_init()
        initialize_weights(self)
        if verbose:
            self.info()


class CHFDNetTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = CHFDNet(cfg, ch=self.data["channels"], nc=self.data["nc"], verbose=verbose)
        if weights is not None:
            model.load(weights)
        return model
