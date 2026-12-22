"""Single-process compatibility layer for the pinned Jukebox runtime subset."""

import torch

import jukebox.utils.dist_adapter as dist


def print_once(msg):
    if (not dist.is_available()) or dist.get_rank() == 0:
        print(msg)


def print_all(msg):
    if not dist.is_available():
        print(msg)
    elif dist.get_rank() % 8 == 0:
        print(f"{dist.get_rank() // 8}: {msg}")


def allgather(x):
    xs = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(xs, x)
    return torch.cat(xs, dim=0)


def allreduce(x, op=dist.ReduceOp.SUM):
    if not dist.is_available():
        return float(x)
    tensor = torch.tensor(x, device="cuda" if torch.cuda.is_available() else "cpu").float()
    dist.all_reduce(tensor, op=op)
    return tensor.item()


def allgather_lists(xs):
    if not dist.is_available():
        return xs
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch = len(xs)
    total = dist.get_world_size() * batch
    lengths = allgather(torch.tensor([len(x) for x in xs], dtype=torch.long, device=device))
    maximum = int(torch.max(lengths))
    values = torch.tensor([[*x, *[0] * (maximum - len(x))] for x in xs], device=device)
    values = allgather(values)
    assert values.shape == (total, maximum)
    return [values[index, : lengths[index]].cpu().numpy().tolist() for index in range(total)]


def setup_dist_from_mpi(
    master_addr="127.0.0.1", backend="nccl", port=29500, n_attempts=5, verbose=False
):
    del master_addr, backend, port, n_attempts, verbose
    # Arrietty owns process placement. The legacy mpi4py launcher is not part of
    # the vendored runtime and is unnecessary for one process on one GPU.
    use_cuda = torch.cuda.is_available()
    local_rank = 0
    if use_cuda:
        torch.cuda.set_device(local_rank)
    return 0, local_rank, torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
