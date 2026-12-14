import os
from dataset import DataLoaderTrain, DataLoaderVal, DataLoaderTest


# 获取训练集对象 ， 断言数据集路径存在 ， 从yaml文件里获得数据集图像配置
def get_training_data(rgb_dir, img_options):
    assert os.path.exists(rgb_dir)
    return DataLoaderTrain(rgb_dir, img_options)

# 同理验证集
def get_validation_data(rgb_dir, img_options):
    assert os.path.exists(rgb_dir)
    return DataLoaderVal(rgb_dir, img_options)

# 同理测试集
def get_test_data(rgb_dir, img_options):
    assert os.path.exists(rgb_dir)
    return DataLoaderTest(rgb_dir, img_options)
