Lesson learned from distributed training:

1/ Measured Metrics
Running on 1 GPU: https://forge.coreweave.com/wandb/tpvt99/day3-resnet-dist-training11/runs/5opjy9ch?nw=nwusertpvt99
Epoch time is rougly 260 seconds per epoch
Forward time/backward time/ grad sync i think i measure not right because all operations are queue. they only execute in all_reduce gpu so not right operation

Running 2: https://forge.coreweave.com/wandb/tpvt99/day3-resnet-dist-training11/runs/trt9qj44?nw=nwusertpvt99. 
Epoch time is roughly 180 seconds at a few beginning steps, later steps reduce to 100 seconds. However I use 64 batch to reduce the GPU's ram because i limit to 8GB per GPU
Train Loss = 0.001
Val Loss = 0.57 around 400k steps then increase to 1 at 1m steps, proving it is overfitting
Val accuracy max is around 0.8542

Running 3: https://forge.coreweave.com/wandb/tpvt99/day3-resnet-dist-training11/runs/brs396ay?nw=nwusertpvt99
Epoch time is surprising reduced to 70 seconds after 100k steps and flatten
Train loss =0.001 same
Val loss = 0.8 and stablize
Val accuracy seems higher 0.86


2/ Loss
1/ There is starting around 2.3 which is log(10) random initialization of 10 classes for CIFAR. Then Peak to 4.5
which is Adam effect without warmup.



3/ How to log
Use if self.rank == 0 for wandb log. we only want to log at rank 0 gpu

Use examples_seen as global step. All dashboard log should unify on this x-axis. Dont use different x-axis for each metric

For Validation: log val accuracy, val loss. At each iteration, we sum up the val accuracy, val loss, and val samples. Then after done iterating, use all_reduce with op='sum' to add all val accuracy/loss/samples. Then the final loss = sum_val_loss/sum_total, and final_accuraacy = sum_val_accuracy/sum_total

For Train, log the loss, forward time, backward time, grad sync time at each iteration. You would also like to log epoch time after each epoch. with distributed sampler, each gpu received same number of samples, therefore, the total samples = local samples * world_size, and u need to increment local_samples every iteration
