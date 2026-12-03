#%%
import sys
import torch as t
import os
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
assert not IN_COLAB, "Should be doing these exercises in VS Code"

# Make sure exercises are in the path
chapter = "chapter0_fundamentals"
section = "part3_optimization"
root_dir = next(p for p in Path.cwd().parents if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))
import part3_optimization.tests as tests

WORLD_SIZE = min(t.cuda.device_count(), 3)

MAIN = __name__ == "__main__"

os.environ["MASTER_ADDR"] = "localhost"
os.environ["MASTER_PORT"] = "12345"

def send_receive(rank, world_size):
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    # So at first, we will see "rank=0 sending" and "rank=1 creating" initialization
    # then because .send() and .recv() is blocking func, .recv() runs if .send() sends
    # Now, .send() first and .recv() received. once received, we will see "rank=1 received" then "rank=0 finished"
    # this is because blocking func so .send() runs if .recv() received sth
    if rank == 0:
        # Send tensor to rank 1
        sending_tensor = t.zeros(1)
        print(f"{rank=}, sending {sending_tensor=}")
        # .send or .recv is a blocking calls. .send() waits until other side to receive
        # so it will be "sending" -> "received" from .recv() -> "finished"
        dist.send(tensor=sending_tensor, dst=2)
        print(f"{rank=}, finished {sending_tensor=}")
    elif rank == 2:
        # Receive tensor from rank 0
        received_tensor = t.ones(1) # Just the buffer of right shape and dtype
        print(f"{rank=}, creating {received_tensor=}")
        dist.recv(received_tensor, src=0) # this line overwrites the tensor's data with our `sending_tensor`
        print(f"{rank=}, received {received_tensor=}")

    dist.destroy_process_group()

if MAIN:
    world_size = 3
    mp.spawn(fn=send_receive, args=(world_size,), nprocs=world_size, join=True)

#%%
def send_receive_nccl(rank, world_size):
    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    device = t.device(f"cuda:{rank}")

    if rank == 0:
        # Create a tensor and send it to rank 1
        sending_tensor = t.tensor([rank], device=device)
        print(f"{rank=}, {device=}, sending {sending_tensor=}")
        dist.send(sending_tensor, dst = 1)
    elif rank == 1:
        # Receive tensor from rank 0 (it needs to be on the GPU before receiving)
        received_tensor = t.tensor([rank], device=device)
        print(f"{rank=}, {device=}, creating {received_tensor=}")
        dist.recv(received_tensor, src=0) # this line overwrites the tensor's data with our `sending_tensor`
        print(f"{rank=}, {device=}, received {received_tensor=}")

    dist.destroy_process_group()


if MAIN:
    assert t.cuda.is_available()
    assert t.cuda.device_count() > 1, "This example requires at least 2 GPUS per machine"
    world_size = 2
    mp.spawn(fn=send_receive_nccl, args=(world_size,), nprocs=world_size, join=True)

# %%
# Just so easy to get vast.ai gpus for training. 
"""
Got the cloud.vast.ai, choose search
1/ first for template, Select Pytorch Vast AI. Launch mode: SSH, Disk about 50GB, 4x GPU recommend around 3060 or 3090
"""
def broadcast(tensor: Tensor, rank: int, world_size: int, src: int=0):
    """
    Broadcast `tensor` from rank `src` to all other ranks (in place) 
    """
    for i in range(world_size):
        if i != rank:
            dist.send(tensor, dst=i)

if MAIN:
    tests.test_broadcast(broadcast, WORLD_SIZE)

# %%
