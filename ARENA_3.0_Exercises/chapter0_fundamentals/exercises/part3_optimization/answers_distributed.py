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
from tqdm import tqdm
import time

IN_COLAB = "google.colab" in sys.modules
assert not IN_COLAB, "Should be doing these exercises in VS Code"

# Make sure exercises are in the path
chapter = "chapter0_fundamentals"
section = "part3_optimization"
root_dir = next(p for p in Path(__file__).parents if (p / chapter).exists())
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

# Comment to run end-to-end
#if MAIN:
    #world_size = 3
    #mp.spawn(fn=send_receive, args=(world_size,), nprocs=world_size, join=True)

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


# Comment to run end-to-end
#if MAIN:
    #assert t.cuda.is_available()
    #assert t.cuda.device_count() > 1, "This example requires at least 2 GPUS per machine"
    #world_size = 2
    #mp.spawn(fn=send_receive_nccl, args=(world_size,), nprocs=world_size, join=True)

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


# Comment to run end-to-end
#if MAIN:
    #tests.test_broadcast(broadcast, WORLD_SIZE)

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
        

# Comment to run end-to-end
#if MAIN:
    #tests.test_reduce(reduce, WORLD_SIZE)
    #tests.test_all_reduce(all_reduce, WORLD_SIZE)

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

# Comment to run end-to-end
#if MAIN:
    #world_size = 2
    #mp.spawn(
        #run_simple_model,
        #args=(world_size,),
        #nprocs=world_size,
        #join=True
    #)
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
    wandb_project: str | None = "day3-resnet-dist-training11"

class DistResNetTrainer:
    args: DistResNetTrainingArgs

    def __init__(self, args: DistResNetTrainingArgs, rank: int, use_cuda: bool):
        self.args = args
        self.rank = rank
        self.device = t.device(f"cuda:{rank}") if use_cuda else t.device("cpu")

    def pre_training_setup(self):
        """
        Initialize wandb, model, optimizer, dataset
        """
        # Step 0. wandb
        if self.rank == 0:
            wandb.init(
                entity = "tpvt99",
                project = self.args.wandb_project,
                name = self.args.wandb_name,
                config = self.args,
                mode = "online" if self.args.use_wandb else "disabled"
            )

        # Because we want to log customly we need to define metric
        # Actually, it is advisble to use only one global_step to log on wandb
        #wandb.define_metric("examples_seen_local")
        #wandb.define_metric("examples_seen_global")
        #wandb.define_metric("loss_local", step_metric = "examples_seen_local")
        #wandb.define_metric("loss_global_sum", step_metric = "examples_seen_global")
        #wandb.define_metric("loss_global_mean", step_metric = "examples_seen_global")
        #wandb.define_metric("val*", step_metric = "examples_seen_global")

        # Step 1. model
        self.model = get_untrained_resnet(n_classes = self.args.n_classes)
        self.model = self.model.to(self.device)
        # Because each self.model is different in spwan() so we need to sync weights
        # so that model's param is EXACTLY THE SAME
        for param in self.model.parameters():
            broadcast(tensor=param.data, rank=self.rank, world_size=self.args.world_size, src=0)

        if self.rank == 0:
            wandb.watch(self.model, log="all", log_freq=50) # .watch not .log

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
        self.test_sampler = t.utils.data.DistributedSampler(
            dataset=self.testset,
            num_replicas=self.args.world_size,
            rank=self.rank
        )

        # Step 4. get dataloader
        self.train_loader = t.utils.data.DataLoader(dataset=self.trainset,
                                                    batch_size=self.args.batch_size, # this is the sub-batch size, i.e., the batch size that each GPU gets
                                                    sampler=self.train_sampler,
                                                    #shuffle=True, cannot have shuffle when having sampler
                                                    pin_memory=True # page-locked host memory makes the CPU -> GPU copy async and faster. For small dataset, may not make a difference
                                                    )
        self.test_loader = t.utils.data.DataLoader(dataset=self.testset,
                                                   batch_size=self.args.batch_size,
                                                   sampler=self.test_sampler)

        self.examples_seen_local = 0
        self.examples_seen_global = 0

    def training_step(self, 
                      imgs: Float[Tensor, "b c h w"], 
                      labels: Float[Tensor, "b"]) -> Tensor:
        t0 = time.time()

        # Step 1. Convert cpu to gpu then transform on GPU
        imgs = imgs.to(self.device)
        labels = labels.to(self.device)
        imgs = IMAGENET_TRANSFORM(imgs)

        # Step 2. Train - forward pass
        logits = self.model(imgs)
        loss = t.nn.functional.cross_entropy(logits, labels)
        t1 = time.time()

        # Step 3. Train - backward pass
        loss.backward()
        t2 = time.time()

        # Have to sync gpu for sum of grad
        for param in self.model.parameters():
            all_reduce(param.grad, rank=self.rank, world_size=self.args.world_size, op='mean')
        t3 = time.time()

        self.optimizer.step()
        self.optimizer.zero_grad()

        self.examples_seen_local += imgs.size(0)
        self.examples_seen_global = self.examples_seen_local * self.args.world_size

        # Log loss of rank = 0, not using all_reduce
        if self.rank == 0:
            wandb.log(data={'loss': loss.item(),
                        'fwd_time': (t1 - t0),
                        'bwd_time': (t2 - t1),
                        'grad_sync_time': (t3 - t2)}, step=self.examples_seen_global)

        return loss

    @t.inference_mode()
    def evaluate(self) -> Tuple[float, float]:
        self.model.eval()

        total_samples = 0
        total_correct = 0
        total_loss = 0.0

        # these 2 should not log, and also should not log loss
        # should only log rank=0 accuracy
        #running_loss_gpus = t.tensor(0.0).to(self.device)
        #running_accuracy_gpus = t.tensor(0.0).to(self.device)
        #running_loss = 0
        #running_accuracy = 0

        pbar = tqdm(self.test_loader, desc=f"Validation", disable = (self.rank != 0))
        for imgs, labels in pbar:
            # Step 1. Convert cpu to gpu and transform on GPU
            imgs = imgs.to(self.device)
            labels = labels.to(self.device)
            imgs = IMAGENET_TRANSFORM(imgs)
            # Step 2. Forward pass
            logits = self.model(imgs)
            loss = t.nn.functional.cross_entropy(logits, labels)
            accuracy = (logits.argmax(dim=-1) == labels).float().sum()

            total_samples += imgs.size(0)
            total_correct += accuracy.item()
            total_loss += loss.item() * imgs.size(0) # cuz loss is mean() so need multiply back

            # Loss is mean so we recover by multiplication
            # should not log running loss/accuracy. Per accuracy of rank=0 is enough
            #running_loss += loss.item() * imgs.size(0)
            #running_accuracy += accuracy.item() * imgs.size(0)

            # for synchonorization of gpus
            # should not log
            #global_example = t.tensor(test_example_seen).to(self.device)
            #all_reduce(global_example, self.rank, self.args.world_size, 'sum')

            #global_loss = t.tensor(running_loss).to(self.device)
            #all_reduce(global_loss, self.rank, self.args.world_size, 'sum')

            #global_accuracy = t.tensor(running_accuracy).to(self.device)
            #all_reduce(global_accuracy, self.rank, self.args.world_size, 'sum')

            pbar.set_postfix(val_loss=f"{loss.item():.3f}", val_accuracy=f"{accuracy.item():.3f}", 
                             ex_local=total_samples, ex_global=len(self.test_loader.dataset))

        #running_loss = running_loss / len(self.test_loader.dataset)
        #running_accuracy = running_accuracy / len(self.test_loader.dataset)
        #global_loss = global_loss / global_example
        #global_accuracy = global_accuracy / global_example

        sync_tensor = t.tensor([total_correct, total_samples, total_loss], device=self.device)
        all_reduce(sync_tensor, rank=self.rank, world_size=self.args.world_size, op='sum')
        total_correct, total_samples, total_loss = sync_tensor.tolist()

        accuracy = total_correct / total_samples
        loss = total_loss / total_samples
        if self.rank == 0:
            wandb.log(data={'val_accuracy': accuracy, 'val_loss': loss}, step=self.examples_seen_global)

        return loss, accuracy
        
    def train(self):
        self.pre_training_setup()

        for epoch in range(self.args.epochs):
            t0 = time.time()
            self.train_sampler.set_epoch(epoch)
            self.model.train()

            pbar = tqdm(self.train_loader, desc=f"Training {epoch+1}/{self.args.epochs}", 
                        dynamic_ncols=True, disable = (self.rank != 0))

            running_loss = 0
            for imgs, labels in pbar:
                loss = self.training_step(imgs=imgs, labels=labels)
                log_loss = loss.cpu().item()

                # self.example_seen can be seen as global_step
                running_loss += log_loss * imgs.size(0)

                # Syncing train's loss of all gpus and log to wandb
                # Nobody will look at global loss, so please dont do this
                #global_loss = t.tensor(running_loss).to(self.device) # it is = sum loss of all samples
                #all_reduce(global_loss, rank=self.rank, world_size=self.args.world_size, op='sum')
                #wandb.log(data={'loss_global_mean': global_loss.item() / examples_seen_global.item()}, step=examples_seen_global.item())

                pbar.set_postfix(loss=f"{loss:.3f}", ex_local=self.examples_seen_local, 
                             ex_global=self.examples_seen_global, 
                             dataset=len(self.train_loader.dataset))

            # Running loss is sum of all sample's loss, so need to divide the train loss
            #train_loss_local = running_loss / self.examples_seen_local # a python number. I was wrong when /self.train_loader because train_loader is all GPUs
            val_loss, val_accuracy = self.evaluate()

            if self.rank == 0:
                wandb.log(data={'epoch_time': (time.time() - t0)}, step=self.examples_seen_global)

            #wandb.log(data={
                #'epoch':epoch+1, # so if you dont define 'epoch', it use default step as in 'examples_seen_local' and 'examples_seen_global'
                #'val_loss': val_loss,
                #'val_accuracy': val_accuracy,
                #'val_loss_global': val_loss_global,
                #'val_accuracy_global': val_accuracy_global})

            # tqdm write clean summary below completed bar without breaking layout
            #if self.rank == 0:
                #tqdm.write(f"Epoch {epoch+1}/{self.args.epochs} Summary | Local Train loss {train_loss_local:.3f} "\
                            #f"Global Train loss {train_loss_global:.3f} "
                            #f"Local Val loss {val_loss:.3f} Local Val Acc {val_accuracy:.3f} "\
                            #f"Global Val Loss {val_loss_global:.3f} Global Val Acc {val_accuracy_global:.3f}")

            # I wonder if I log separately val accuracy then what happens
            # Haha actually each log(data=) is one table so nothing interesting for this separate log
            #wandb.log(data={'validation_accuracy': val_accuracy},
                      #step = self.example_seen)

def dist_train_resnet_from_scratch(rank, world_size):
    use_cuda = t.cuda.is_available() and t.cuda.device_count() >= world_size
    dist.init_process_group(backend="nccl" if use_cuda else "gloo", rank=rank, world_size=world_size)

    device = t.device(f"cuda:{rank}") if use_cuda else t.device("cpu")

    if use_cuda:
        t.cuda.set_device(device)

    try: # I was wrong to put try/finally in MAIN. it should be here as each process owns wandb, cuda context and it needs to clean on its own
        args = DistResNetTrainingArgs(world_size=world_size, use_wandb=True)
        trainer = DistResNetTrainer(args, rank, use_cuda)
        trainer.train()
    finally:
        if rank == 0:
            wandb.finish()
            wandb.teardown()
        dist.destroy_process_group()

if MAIN:
    world_size = max(t.cuda.device_count(), 1) # I need to use max(.., 1) because for machine without gpu, no cuda so without max, it won't spawn anything to train
    #assert world_size >= 4 # probablly comment out on real gpu so it is real parallel training
    mp.spawn(fn=dist_train_resnet_from_scratch, 
            args=(world_size,),
            nprocs=world_size,
            join=True)

#%%
#epochs = 10
#data = t.randn(100,10)
#from tqdm import tqdm
#import time

#for epoch in range(epochs):
    #pbar = tqdm(data, desc = f"Training {epoch}|{epochs}", leave=True, dynamic_ncols=True)
    #for x in pbar:
        #pbar.set_postfix(loss=f"{x.mean().item():.3f}")
        #time.sleep(0.01)
    #pbar.write(f"EPoch {epoch+1} Summary: Train 0.3 Val 0.7")

# %%
