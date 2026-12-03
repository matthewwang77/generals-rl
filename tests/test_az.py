import torch
from generals.az import AZNet


def test_aznet_forward_shapes():
    net = AZNet(size=10)
    x = torch.zeros(2, 7, 10, 10)
    policy, value = net(x)
    assert policy.shape == (2, 400)
    assert value.shape == (2,)
    assert (value >= -1).all() and (value <= 1).all()
