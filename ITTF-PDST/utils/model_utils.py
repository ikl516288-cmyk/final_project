import torch
import os
from collections import OrderedDict

# 冻结 -- 遍历模型，把参数计算梯度False 
# PyTorch 会把它当成一个常数。反向传播时直接跳过它，它没有梯度（p.grad 为 None），优化器也不会更新它
# 一般  拿到了一个训练好的大模型加入自己的模型里面，大模型的参数冻结，只训练自己的模型的其他部分更新  
# ||  训练新加入的头部（head）--> 训练好头部之后整体解冻微调
def freeze(model):
    for p in model.parameters():
        p.requires_grad = False


# 解冻 PyTorch 会记录这个参数的所有计算过程（构建计算图）。
# 在 loss.backward() 时，会计算它的梯度（p.grad）。在 optimizer.step() 时，会根据梯度更新它
# 一般  从头开始训练 ||  整体微调系统  ||  推理/测试阶段会直接no_grad，不用显式解冻
def unfreeze(model):
    for p in model.parameters():
        p.requires_grad = True


# 检查是否被冻结
def is_frozen(model):
    x = [p.requires_grad for p in model.parameters()]
    return not all(x)



# 把当前的训练状态（包含 epoch、模型权重、优化器状态等，作为一个字典 state）存到硬盘上，文件名包含 epoch 数
def save_checkpoint(model_dir, state, session):
    epoch = state['epoch']
    model_out_path = os.path.join(model_dir, "model_epoch_{}_{}.pth".format(epoch, session))
    torch.save(state, model_out_path)


# 直接单卡训练，保存的权重字典 key 可能是 conv_first.weight 
# ||  用了 nn.DataParallel (多卡并行训练)，保存的 key 会自动加上 module. 前缀，变成 module.conv_first.weight
def load_checkpoint(model, weights):
    checkpoint = torch.load(weights)
    try:
        model.load_state_dict(checkpoint["state_dict"])
    except:
        state_dict = checkpoint["state_dict"]
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():  # 用 k[7:] 把前 7 个字符（即 module.）切掉，重新构建一个干净的 new_state_dict 给模型加载
            name = k[7:]  # remove `module.`
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict)

# 多卡训练的时候，模型会被包裹在一层“外壳”里。此时保存的权重，每一层的名字前面都会多出一个前缀 "module."
# 比如单卡保存的是"conv1.weight": tensor([...]),  多卡是 "module.conv1.weight": tensor([...]),
def load_checkpoint_multigpu(model, weights):
    checkpoint = torch.load(weights)
    state_dict = checkpoint["state_dict"]
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:]  # remove `module.`
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)


# 从weights得到断点开始的epoch
def load_start_epoch(weights):
    checkpoint = torch.load(weights)
    epoch = checkpoint["epoch"]
    return epoch


# 从weights里加载断点的 优化器
def load_optim(optimizer, weights):
    checkpoint = torch.load(weights)
    optimizer.load_state_dict(checkpoint['optimizer'])
    # for p in optimizer.param_groups: lr = p['lr']
    # return lr


