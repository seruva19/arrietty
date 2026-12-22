# Simple gradient checkpointing. Works with distributed data parallel
import torch as t

def checkpoint(func, inputs, params, flag):
    if flag:
        args = inputs + tuple(params)
        return CheckpointFunction.apply(func, len(inputs), *args)
    else:
        return func(*inputs)

class CheckpointFunction(t.autograd.Function):
    @staticmethod
    def forward(ctx, run_function, length, *args):
        ctx.run_function = run_function
        ctx.input_tensors = list(args[:length])
        ctx.input_params = list(args[length:])
        with t.no_grad():
            output_tensors = ctx.run_function(*ctx.input_tensors)
        return output_tensors

    @staticmethod
    def backward(ctx, *output_grads):
        for i in range(len(ctx.input_tensors)):
            temp = ctx.input_tensors[i]
            ctx.input_tensors[i] = temp.detach()
            ctx.input_tensors[i].requires_grad = temp.requires_grad
        with t.enable_grad():
            output_tensors = ctx.run_function(*ctx.input_tensors)
        # LoRA freezes almost all upstream parameters. Modern PyTorch rejects
        # non-differentiable tensors passed to ``autograd.grad`` even when
        # ``allow_unused`` is true, whereas the original full-model trainer
        # happened to mark every parameter trainable. Differentiate only the
        # live inputs/parameters, then restore the positional ``None`` entries
        # expected by ``autograd.Function.backward``.
        targets = ctx.input_tensors + ctx.input_params
        live = [(index, value) for index, value in enumerate(targets) if value.requires_grad]
        live_grads = t.autograd.grad(
            output_tensors,
            [value for _index, value in live],
            output_grads,
            allow_unused=True,
        )
        input_grads = [None] * len(targets)
        for (index, _value), gradient in zip(live, live_grads, strict=True):
            input_grads[index] = gradient
        del ctx.input_tensors
        del output_tensors
        return (None, None, *input_grads)
