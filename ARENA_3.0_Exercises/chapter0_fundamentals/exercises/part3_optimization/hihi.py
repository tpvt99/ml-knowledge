#%%
import sys
import torch as t
import os
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor
from pathlib import Path
from typing import Callable, Iterable, Literal, Tuple
from dataclasses import dataclass
import wandb
from jaxtyping import Float

IN_COLAB = "google.colab" in sys.modules
assert not IN_COLAB, "Should be doing these exercises in VS Code"

# Make sure exercises are in the path
chapter = "chapter0_fundamentals"
section = "part3_optimization"
#root_dir = next(p for p in Path.cwd().parents if (p / chapter).exists())
#print(root_dir)
print(Path(__file__))
print(Path(__file__).parent)
print(Path(__file__).parent.resolve())
print(Path(__file__).parents)
root_dir = next(p for p in Path(__file__).parents if (p / chapter).exists())
print(root_dir)
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))
import part3_optimization.tests as tests
from part2_cnns.solutions import ResNet34, Linear
from fundamentals_utils import CIFAR10, IMAGENET_TRANSFORM
print(sys.path)

os.environ["MASTER_ADDR"] = "localhost"
os.environ["MASTER_PORT"] = "12345"
# %%
def broadcast(tensor: Tensor, rank: int, world_size: int, src: int=0):
    """
    Broadcast `tensor` from rank `src` to all other ranks (in place) 
    """

    """
    I think each other rank, we need to .copy_ tensor [0] to other
    So this mean for rank=0, we send it (broadcast)
    and rank different 0, we receive from rank=0
    """

    # if rank = 0, we send tensor, it is blocking operation so other must receive
    if rank == src:
        for i in range(world_size):
            if i != src:
                dist.send(tensor, i)
                #print(f"{rank=} sending tensor {tensor=}")

    # if rank != 0, we must receive
    if rank != src:
        received_tensor = t.zeros_like(tensor)
        dist.recv(received_tensor, src)  # tensor is inplaced changed
        tensor.copy_(received_tensor)
        #print(f"{rank=} received tensor {tensor=}")

def run_broadcast(rank: int, world_size: int, broadcast):
    use_cuda = t.cuda.is_available() and t.cuda.device_count() >= world_size
    dist.init_process_group(backend="nccl" if use_cuda else "gloo", rank=rank, world_size=world_size)
    device = t.device(f"cuda:{rank}") if use_cuda else t.device("cpu")

    # For GPU, we need to tell a process which GPU to use because Nccl needs each rank on its
    # own GPU. With gloo no GPU to ru to pick so all 4 processes share a CPU
    if use_cuda:
        t.cuda.set_device(device)

    # Create a tensor for each rank with its rank as the value
    tensor = t.tensor([float(rank)], dtype=t.float32).to(device)

    # Run broadcast operation (tensor is broadcasted from rank 0 to all ranks)
    broadcast(tensor, rank, world_size, src=0)

    # Check and print results on all ranks
    print(f"Rank {rank} broadcasted tensor: expected 0.0 (from rank 0), got {tensor}")
    t.testing.assert_close(tensor, t.full_like(tensor, 0.0))

    dist.destroy_process_group()


def test_broadcast(broadcast, world_size):
    world_size = world_size  # Number of processes (simulated ranks)
    mp.spawn(run_broadcast, args=(world_size, broadcast), nprocs=world_size, join=True)
    print("All tests in `test_broadcast` passed!")

if __name__ == "__main__":
    WORLD_SIZE = 4
    test_broadcast(broadcast, WORLD_SIZE)