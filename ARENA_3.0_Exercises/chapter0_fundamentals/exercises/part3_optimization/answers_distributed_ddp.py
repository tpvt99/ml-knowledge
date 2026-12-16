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
from torch.nn.parallel import DistributedDataParallel as DDP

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

# This is only for syncing number of samples, loss, accuracy accross GPU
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
    batch_size: int = 64
    epochs: int = 30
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
    wandb_name: str = "4gpu-2060-ddp"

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

        # Step 1. model
        self.model = get_untrained_resnet(n_classes = self.args.n_classes)
        self.model = self.model.to(self.device)
        self.model = DDP(self.model, device_ids=[self.rank])
        # When wrapping in DDP, I dont think we need to manually sync
        #for param in self.model.parameters():
            #broadcast(tensor=param.data, rank=self.rank, world_size=self.args.world_size, src=0)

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

        # DDP will sync for us
        #for param in self.model.parameters():
            #all_reduce(param.grad, rank=self.rank, world_size=self.args.world_size, op='mean')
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

            pbar.set_postfix(val_loss=f"{loss.item():.3f}", val_accuracy=f"{accuracy.item():.3f}", 
                             ex_local=total_samples, ex_global=len(self.test_loader.dataset))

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
    mp.spawn(fn=dist_train_resnet_from_scratch, 
            args=(world_size,),
            nprocs=world_size,
            join=True)