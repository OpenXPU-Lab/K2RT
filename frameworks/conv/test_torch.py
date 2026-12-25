"""Offline torch.nn.Module integration, with the host-only provider."""
import os
import sys
import torch
from torch import nn
from torch.nn import functional as F

from torch_conv import Conv2d


def reject(fn):
    try:
        fn()
    except (ValueError, TypeError, RuntimeError):
        return
    raise AssertionError('expected rejection')


def test(exe):
    torch.manual_seed(79)
    for bias in (True,False):
        layer = nn.Conv2d(32,64,3,padding=1,bias=bias).eval()
        x = torch.randn(1,32,15,13).transpose(2,3)
        with torch.no_grad():
            layer.weight[0].zero_()
            layer.weight[1].mul_(20)
        op = Conv2d.from_float(layer,exe,pd=0)
        assert isinstance(op,nn.Module)
        expected_w = layer.weight.detach()
        sw = expected_w.abs().amax((1,2,3),keepdim=True)
        qw = (expected_w*127/torch.where(sw>0,sw,1)).round()
        sx = x.abs().max()
        qx = (x*127/sx).round()
        dots = F.conv2d(qx.double(),qw.double(),padding=1).float()
        expect = dots*(sx*sw.view(1,-1,1,1)/16129)
        if bias:
            expect += layer.bias.detach().view(1,-1,1,1)
        with torch.no_grad():
            layer.weight.zero_()
        actual = op(x)
        torch.testing.assert_close(actual,expect,rtol=0,atol=0)
        assert not actual.requires_grad and actual.is_contiguous()
        for bad in (x.half(), x[0], x.expand(2,-1,-1,-1), x[:,:1],
                    x.clone().requires_grad_(), x*float('nan'), torch.randn(1,32,65,3)):
            reject(lambda: op(bad))
        os.environ['K2RT_MOCK_FAIL']='submit'
        reject(lambda: op(x))
        del os.environ['K2RT_MOCK_FAIL']
    for module in (nn.Conv2d(32,32,3,padding=1),nn.Conv2d(32,32,1).eval(),
                   nn.Conv2d(32,32,3,padding=1,groups=2).eval(),
                   nn.Conv2d(32,32,3,padding=1,stride=2).eval(),
                   nn.Conv2d(32,32,3,padding=1,padding_mode='reflect').eval()):
        reject(lambda: Conv2d.from_float(module,exe))
    print('PASS torch',torch.__version__,'module on mock KL1, noncontiguous + bias/no bias + no fallback')


if __name__=='__main__':
    test(sys.argv[1])
