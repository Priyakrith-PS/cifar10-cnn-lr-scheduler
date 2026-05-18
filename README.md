# CIFAR-10 CNN with Learning Rate Scheduler

Trains a custom CNN on CIFAR-10 using Adam with a StepLR learning rate scheduler (`step_size=10, γ=0.1`). Plots the learning rate decay curve alongside training loss to show how scheduled LR reduction stabilizes training in later epochs.

## Architecture
`Conv(3→32) → ReLU → MaxPool → Flatten → Linear(7200→10)`

## What's covered
- CIFAR-10 data loading with TorchVision
- Custom CNN with PyTorch `nn.Sequential`
- StepLR scheduler — LR drops by 10x every 10 epochs
- Learning rate curve visualization
- Training accuracy evaluation

## Tech
Python, PyTorch, TorchVision, Matplotlib

## Run
```bash
jupyter notebook cifar10_cnn_lr_scheduler.ipynb
```
