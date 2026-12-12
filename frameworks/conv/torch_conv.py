"""Explicit inference-only W8A8 Conv2d bridge, CPU tensors at the boundary."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from torch import nn


def _check(t):
    if (t.device.type!='cpu' or t.dtype!=torch.float32 or t.layout!=torch.strided or
            t.requires_grad or not torch.isfinite(t).all()):
        raise ValueError('expected finite strided CPU float32 without gradients')


class Conv2d(nn.Module):
    """One synchronous process and one pool per call. No CPU fallback."""

    @classmethod
    def from_float(cls, layer, executable, pd=0):
        if (type(layer) is not nn.Conv2d or layer.training or layer.groups!=1 or
                layer.stride!=(1,1) or layer.dilation!=(1,1) or layer.kernel_size!=(3,3) or
                layer.padding!=(1,1) or layer.padding_mode!='zeros'):
            raise ValueError('requires eval Conv2d, 3x3, padding=1, stride=dilation=groups=1')
        return cls(layer.weight.detach(), None if layer.bias is None else layer.bias.detach(),
                   executable,pd)

    def __init__(self,weight,bias,executable,pd=0):
        super().__init__()
        _check(weight)
        if type(pd) is not int or pd not in (0,1):
            raise ValueError('PD must be 0 or 1')
        o,c,kh,kw = weight.shape
        if any(not 0<v<=320 or v%32 for v in (o,c)) or (kh,kw)!=(3,3):
            raise ValueError('expected [O,C,3,3], O and C multiples of 32 up to 320')
        if bias is None:
            bias = weight.new_zeros(o)
        _check(bias)
        if bias.shape!=(o,):
            raise ValueError('expected one bias per output channel')
        self.register_buffer('weight',weight.clone().contiguous())
        self.register_buffer('bias',bias.clone().contiguous())
        self.executable = str(Path(executable).resolve(strict=True))
        self.pd = pd
        self.eval()

    def forward(self,x):
        _check(x)
        _check(self.weight)
        _check(self.bias)
        n,c,h,w = x.shape
        o = self.weight.shape[0]
        if (self.training or n!=1 or c!=self.weight.shape[1] or
                not 0<h<=64 or not 0<w<=64):
            raise ValueError('expected inference NCHW [1,C,H,W], H,W in 1..64')
        with tempfile.TemporaryDirectory(prefix='k2rt-conv-') as tmp:
            root = Path(tmp)
            for name,value in [('x',x),('w',self.weight),('bias',self.bias)]:
                value.resolve_neg().contiguous().numpy().tofile(root/(name+'.f32'))
            cmd = [self.executable,'full',str(self.pd),tmp,*map(str,(c,o,h,w))]
            run = subprocess.run(cmd,cwd=tmp,capture_output=True,text=True)
            if run.returncode:
                raise RuntimeError(f'K2RT failed ({run.returncode}) {run.stderr}')
            receipt = json.loads((root/'receipt.json').read_text())
            fields = dict(pd=self.pd,positions=h*w,height=h,width=w,input_channels=c,n=o,
                          k=c*9,mode='full',profile='custom',consumed=1,release_error=0,allocated_mask=0)
            if any(receipt.get(k)!=v for k,v in fields.items()):
                raise RuntimeError('inconsistent K2RT receipt')
            y = np.fromfile(root/'y.f32',dtype='<f4').reshape(1,o,h,w)
            if not np.isfinite(y).all():
                raise RuntimeError('invalid K2RT output')
            return torch.from_numpy(y)
