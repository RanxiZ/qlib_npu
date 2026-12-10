import torch
from torch.nn.functional import linear

class WeightGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, hidden, weight):
        ctx.save_for_backward(hidden)
        return output

    @staticmethod
    def backward(ctx, grad):
        hidden, = ctx.saved_tensors
        return grad, None, (grad * hidden).sum(0, keepdim=True)

def forward(layer, hidden):
    if not torch.is_grad_enabled():
        return linear(hidden, layer.weight, layer.bias)
    output = linear(hidden, layer.weight.detach(), layer.bias)
    return WeightGradient.apply(output, hidden.detach(), layer.weight)

class ReducedWeightLinear(torch.nn.Linear):
    def forward(self, hidden):
        return forward(self, hidden)
