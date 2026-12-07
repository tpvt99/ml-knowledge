#%%
import sys
import torch as t
import os
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor
from pathlib import Path
from typing import Callable, Iterable, Literal
from dataclasses import dataclass
import wandb
from jaxtyping import Float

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
from part2_cnns.solutions import ResNet34, Linear
from fundamentals_utils import CIFAR10, IMAGENET_TRANSFORM

WORLD_SIZE = min(t.cuda.device_count(), 3)

MAIN = __name__ == "__main__"

os.environ["MASTER_ADDR"] = "localhost"
os.environ["MASTER_PORT"] = "12345"

#%%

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
        dist.send(tensor=sending_tensor, dst=1)
        print(f"{rank=}, finished 1 {sending_tensor=}")
        dist.send(tensor=sending_tensor, dst=2)
        print(f"{rank=}, finished 2 {sending_tensor=}")
    elif rank == 1:
        # Receive tensor from rank 0
        received_tensor = t.ones(1) # Just the buffer of right shape and dtype
        print(f"{rank=}, creating {received_tensor=}")
        dist.recv(received_tensor, src=0) # this line overwrites the tensor's data with our `sending_tensor`
        print(f"{rank=}, received {received_tensor=}")
    elif rank == 2:
        received_tensor = t.tensor([19]) # Just the buffer of right shape and dtype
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


if MAIN:
    tests.test_broadcast(broadcast, WORLD_SIZE)

#%%
def reduce(tensor, rank, world_size, dst=0, op: Literal["sum", "mean"]="sum"):
    """
    Reduce tensors to rank `dst`, so this process contains the sum or mean of all tensors
    across processes.
    """

    """
    So for reduce, if rank == dst, we receive all from other source and do op
    But for rank != dst, we send, then done
    """

    # if rank is different dst, we send the tensor to dst
    if rank != dst:
        dist.send(tensor=tensor, dst=dst)
        return

    # if rank is dst, we need to receive from all other ranks, blocking until received all
    tensor_list = [tensor]
    if rank == dst:
        for other_rank in range(world_size):
            if other_rank != dst:
                received_tensor = t.zeros_like(tensor)
                dist.recv(received_tensor, src = other_rank)
                tensor_list.append(received_tensor)
    
    tensor_list = t.stack(tensor_list, dim=0)
    if op == "sum":
        tensor.copy_(tensor_list.sum(dim=0))
    elif op == "mean":
        tensor.copy_(tensor_list.mean(dim=0))

def all_reduce(tensor, rank, world_size, op: Literal["sum", "mean"] = "sum"):
    """
    Allreduce the tensor across all ranks, using 0 as the initial gathering rank 
    """

    """
    Initially( the below code), I just send and receive but i think it is wrong
    because send/recv is blocking operation, have to send and other receive first so next
    send is executed. that's why they have "using 0 as the initial gathering rank"

    # We need to broadcast the tensor
    for other_rank in range(world_size):
        if rank != other_rank:
            dist.send(tensor, dst = other_rank)

    # Then for ourself we need to receive the tensor
    tensor_list = [tensor]
    for other_rank in range(world_size):
        if rank != other_rank:
            received_tensor = t.zeros_like(tensor)
            dist.recv(received_tensor, src = other_rank)
            tensor_list.append(received_tensor)
    """

    # I wonder using rank 0 as the centerpiece instead of n^2 connections
    
    # if rank = 0, we receive then send later
    if rank == 0:
        tensor_list = [tensor]
        for other_rank in range(world_size):
            if other_rank != rank:
                received_tensor = t.zeros_like(tensor)
                dist.recv(received_tensor, src = other_rank)
                tensor_list.append(received_tensor)
        tensor_list = t.stack(tensor_list, dim=0)

        if op == "sum":
            tensor.copy_(tensor_list.sum(dim=0))
        elif op == "mean":
            tensor.copy_(tensor_list.mean(dim=0))

        for other_rank in range(world_size):
            if other_rank != rank:
                dist.send(tensor, dst = other_rank)

    # if rank != 0, we send so rank=0 can receive, but later we need to receive from 0
    if rank != 0:
        dist.send(tensor, dst=0)

        # Then we need to receive
        received_tensor = t.zeros_like(tensor)
        dist.recv(received_tensor, src = 0)
        tensor.copy_(received_tensor)

    ## OMG 2 lines:
    # reduce -> broadcast, centered at rank 0
        

if MAIN:
    tests.test_reduce(reduce, WORLD_SIZE)
    tests.test_all_reduce(all_reduce, WORLD_SIZE)

# %%
class SimpleModel(t.nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.param = t.nn.Parameter(t.tensor([2.0]))

    def forward(self, x: Tensor):
        return x - self.param

def run_simple_model(rank, world_size):
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    device = t.device(f"cuda:{rank}")
    model = SimpleModel().to(device) # Move the model to the device corresponding to this process
    optimizer = t.optim.SGD(model.parameters(), lr=0.1)

    input = t.tensor([rank], dtype=t.float32, device=device)
    output = model(input)
    loss = output.pow(2).sum()
    print(f"{loss=} {output=}")
    loss.backward() # Each rank has separate gradients at this point

    print(f"Rank {rank}, before all_reduce, grads: {model.param.grad=}")
    all_reduce(model.param.grad, rank, world_size) # Synchronize gradients
    print(f"Rank {rank}, after reduce, synced grads (summed over processes): {model.param.grad=}")

    optimizer.step() # Step with the optimizer (this will update all models the same way)
    print(f"Rank {rank} new param: {model.param.data}")

    dist.destroy_process_group()

if MAIN:
    world_size = 2
    mp.spawn(
        run_simple_model,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )
# %%
def get_untrained_resnet(n_classes: int) -> ResNet34:
    """
    Gets untrained resnet using codee from part2_cnns.solutions
    """
    resnet = ResNet34()
    resnet.out_layers[-1] = Linear(resnet.out_features_per_group[-1], n_classes)
    return resnet


@dataclass
class ResNetFinetuningArgs:
    n_classes: int = 10
    batch_size: int = 128
    epochs: int = 3
    learning_rate: float = 1e-3
    weight_decay: float = 0.0

@dataclass
class WandbResNetFinetuningArgs(ResNetFinetuningArgs):
    """Contains new params for use in wandb.init, as well as all the ResNetFinetuningArgs params"""
    wandb_project: str | None = "day3-resnet"
    wandb_name: str | None = None
    use_wandb: bool = False

@dataclass
class DistResNetTrainingArgs(WandbResNetFinetuningArgs):
    world_size: int = 1
    wandb_project: str | None = "day3-resnet-dist-training"

class DistResNetTrainer:
    args: DistResNetTrainingArgs

    def __init__(self, args: DistResNetTrainingArgs, rank: int):
        self.args = args
        self.rank = rank
        self.device = t.device(f"cuda:{rank}")

    def pre_training_setup(self):
        """
        Initialize wandb, model, optimizer, dataset
        """
        # Step 0. wandb
        wandb.init(
            entity = "tpvt99",
            project = self.args.wandb_project,
            name = self.args.wandb_name,
            config = self.args,
            mode = "online" if self.args.use_wandb else "disabled"
        )

        wandb.log(data = self.model, log="all", log_freq=50)

        # Step 1. model
        self.model = get_untrained_resnet(n_classes = self.args.n_classes)
        # Step 2. optimizer
        self.optimizer = t.optim.AdamW(params = self.model.parameters(),
                                       lr = self.args.learning_rate,
                                       weight_decay = self.args.weight_decay)
        # Step 3. dataset
        self.trainset = CIFAR10(train=True)
        self.testset = CIFAR10(train=False)

        self.train_sampler = t.utils.data.DistributedSampler(
            dataset = self.trainset,
            num_replicas = self.args.world_size, # we'll divide each batch up into this many random sub-batches
            rank=self.rank, # this determines which sub-batch this process gets
        )

        # Step 4. get dataloader
        self.train_loader = t.utils.data.DataLoader(dataset=self.trainset,
                                                    batch_size=self.args.batch_size, # this is the sub-batch size, i.e., the batch size that each GPU gets
                                                    sampler=self.train_sampler,
                                                    shuffle=True,
                                                    pin_memory=True # page-locked host memory makes the CPU -> GPU copy async and faster. For small dataset, may not make a difference
                                                    )
        self.test_loader = t.utils.data.DataLoader(datset=self.testset,
                                                   batch_size=self.args.batch_size,
                                                   shuffle=False)

        self.log = {'loss': [], 'accuracy': []}
        self.example_seen = 0

    def training_step(self, 
                      imgs: Float[Tensor, "b c h w"], 
                      labels: Float[Tensor, "b"]) -> Tensor:
        # Step 1. Convert cpu to gpu
        imgs = imgs.to(self.device)
        labels = labels.to(self.device)

        # Step 2. Train - forward pass
        logits = self.model(imgs)
        loss = t.nn.functional.cross_entropy(logits, labels)

        # Step 3. Train - backward pass
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()

        log_loss = loss.cpu().numpy()

        self.example_seen += imgs.size(0)
        wandb.log(data={'loss': log_loss}, step=self.example_seen)
        self.log['loss'].append(log_loss)


    @t.inference_mode()
    def evaluate(self) -> float:
        pass

    def train(self):
        self.model = self.model.to(self.device)

        for epoch in self.args.epochs:
            self.model.train()
            for imgs, labels in self.train_loader:


def dist_train_resnet_from_scratch(rank, world_size):
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    args = DistResNetTrainingArgs(world_size=world_size, use_wandb=False)
    trainer = DistResNetTrainer(args, rank)
    try:
        trainer.train()
    finally:
        wandb.teardown()
        wandb.finish()
    dist.destroy_process_group()

if MAIN:
    world_size = t.cuda.device_count()
    mp.spawn(fn=dist_train_resnet_from_scratch, 
             args=(world_size,),
             nprocs=world_size,
             join=True)