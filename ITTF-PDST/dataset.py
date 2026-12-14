import os
from torch.utils.data import Dataset
import torch
from PIL import Image
import torchvision.transforms.functional as TF
import random


# 限制输入文件的图片文件类型
def is_image_file(filename):
    return any(filename.endswith(extension) for extension in ['jpeg', 'JPEG', 'jpg', 'png', 'JPG', 'PNG', 'gif'])


# 训练集 -- 输入 rgb_dir和img_options 输出 tar_img, inp_img, filename当前图像文件的 gt 输入 文件名
class DataLoaderTrain(Dataset):
    def __init__(self, rgb_dir, img_options=None):
        super(DataLoaderTrain, self).__init__()
        self.rgb_dir=rgb_dir
        self.inp_files = sorted(os.listdir(os.path.join(rgb_dir, 'input')))  # 训练的input文件夹里所有文件集合

        self.img_options = img_options

        self.ps = self.img_options['patch_size']

        self.img_num = len(self.inp_files)  # 训练集长度

    def __len__(self):
        return self.img_num

    def __getitem__(self, index):
        img_name = self.inp_files[index] # 图像名=文件名
        img_name_GT = img_name.split('.')[0]  
        img_name_GT = img_name_GT + '.png' # 高清图路径？文件名.png ， input和target文件夹里面文件名是对应的，target里面后缀是png
        ps = self.ps

        inp_img = Image.open(os.path.join(self.rgb_dir, 'input',img_name)).convert('RGB')  # 打开对照图像对
        tar_img = Image.open(os.path.join(self.rgb_dir, 'target',img_name_GT)).convert('RGB')


        w, h = tar_img.size
        padw = ps - w if w < ps else 0  # 根据patch_size填充图像wh满足切割
        padh = ps - h if h < ps else 0

        # Reflect Pad in case image is smaller than patch_size
        if padw != 0 or padh != 0:  # 进行镜像边缘填充，防止报错
            inp_img = TF.pad(inp_img, (0, 0, padw, padh), padding_mode='reflect')
            tar_img = TF.pad(tar_img, (0, 0, padw, padh), padding_mode='reflect')

        inp_img = TF.to_tensor(inp_img)  # 转为tensor【C，W，H】的0-1的浮点数 open一般打开的是np文件【W，H，C】的0-255，
        tar_img = TF.to_tensor(tar_img)

        hh, ww = tar_img.shape[1], tar_img.shape[2]

        rr = random.randint(0, hh - ps)  # 随机裁剪 rr、cc是随机初始坐标
        cc = random.randint(0, ww - ps)
        aug = random.randint(0, 8)  # 数据增强 随机0-7

        # Crop patch 随机裁剪出 p*p 的patch
        inp_img = inp_img[:, rr:rr + ps, cc:cc + ps]
        tar_img = tar_img[:, rr:rr + ps, cc:cc + ps]

        # Data Augmentations
        if aug == 1: # 水平翻转
            inp_img = inp_img.flip(1)
            tar_img = tar_img.flip(1)
        elif aug == 2: # 垂直翻转
            inp_img = inp_img.flip(2)
            tar_img = tar_img.flip(2)
        elif aug == 3: # 旋转90
            inp_img = torch.rot90(inp_img, dims=(1, 2))
            tar_img = torch.rot90(tar_img, dims=(1, 2))
        elif aug == 4: # 旋转180
            inp_img = torch.rot90(inp_img, dims=(1, 2), k=2)
            tar_img = torch.rot90(tar_img, dims=(1, 2), k=2)
        elif aug == 5: # 旋转270
            inp_img = torch.rot90(inp_img, dims=(1, 2), k=3)
            tar_img = torch.rot90(tar_img, dims=(1, 2), k=3)
        elif aug == 6: # 水平翻转+旋转90
            inp_img = torch.rot90(inp_img.flip(1), dims=(1, 2))
            tar_img = torch.rot90(tar_img.flip(1), dims=(1, 2))
        elif aug == 7: # 垂直翻转+旋转90
            inp_img = torch.rot90(inp_img.flip(2), dims=(1, 2))
            tar_img = torch.rot90(tar_img.flip(2), dims=(1, 2))

        # filename = os.path.splitext(os.path.split(tar_path)[-1])[0]
        filename =img_name
        return tar_img, inp_img, filename


# 验证集 -- 类似于Train的数据载入 但是没有随机裁剪（而是中心裁剪，保证每次验证都是同一个地方）和变换
class DataLoaderVal(Dataset):
    def __init__(self, rgb_dir, img_options=None, rgb_dir2=None):
        super(DataLoaderVal, self).__init__()
        self.rgb_dir=rgb_dir
        self.inp_files = sorted(os.listdir(os.path.join(rgb_dir, 'input')))
        self.img_options = img_options
        self.ps = self.img_options['patch_size']
        self.img_num = len(self.inp_files)

    def __len__(self):
        return self.img_num

    def __getitem__(self, index):
        # read image, and scale [0, 1] to [-1, 1]
        img_name = self.inp_files[index]
        img_name_GT = img_name.split('.')[0]
        img_name_GT = img_name_GT + '.png'
        inp_img = Image.open(os.path.join(self.rgb_dir, 'input',img_name)).convert('RGB')
        tar_img = Image.open(os.path.join(self.rgb_dir, 'target',img_name_GT)).convert('RGB')


        # Validate on center crop
        if self.ps is not None: # 进行中心裁剪
            inp_img = TF.center_crop(inp_img, (self.ps, self.ps))
            tar_img = TF.center_crop(tar_img, (self.ps, self.ps))

        inp_img = TF.to_tensor(inp_img)
        tar_img = TF.to_tensor(tar_img)

        filename =img_name
        return tar_img, inp_img, filename

# 测试集 -- 只有输入没有gt 输出只有input和文件名 ， 没有裁剪和翻转
class DataLoaderTest(Dataset):
    def __init__(self, inp_dir, img_options):
        super(DataLoaderTest, self).__init__()

        inp_files = sorted(os.listdir(inp_dir))
        self.inp_filenames = [os.path.join(inp_dir, x) for x in inp_files if is_image_file(x)]

        self.inp_size = len(self.inp_filenames)
        self.img_options = img_options

    def __len__(self):
        return self.inp_size

    def __getitem__(self, index):
        path_inp = self.inp_filenames[index]
        filename = os.path.splitext(os.path.split(path_inp)[-1])[0]
        inp = Image.open(path_inp).convert('RGB')

        inp = TF.to_tensor(inp)
        return inp, filename
