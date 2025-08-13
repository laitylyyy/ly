import torch
import torch.nn as nn
import torch.nn.functional as F

class ThreeDUnet(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3,  **kwargs):
        super().__init__()

        # 第一层从左到右
        self.fc_11 = Conv3dBatchNormReLU(in_channels, 32, 1)        # in
        self.fc_12 = Conv3dBatchNormReLU(32, 64, kernel_size)
        self.fc_13 = Conv3dBatchNormReLU(64+128, 64, kernel_size)
        self.fc_14 = Conv3dBatchNormReLU(64, 64, kernel_size)
        self.fc_15 = nn.Conv3d(64, out_channels, 1)                 # out

        # 第二层从左到右
        self.fc_21 = Conv3dBatchNormReLU(64, 64, kernel_size)       # maxpooling
        self.fc_22 = Conv3dBatchNormReLU(64, 128, kernel_size)
        self.fc_23 = Conv3dBatchNormReLU(128+256, 128, kernel_size)
        self.fc_24 = Conv3dBatchNormReLU(128, 128, kernel_size)

        # 第三层从左到右
        self.fc_31 = Conv3dBatchNormReLU(64, 128, kernel_size)      # maxpooling
        self.fc_32 = Conv3dBatchNormReLU(128, 256, kernel_size)
        self.fc_33 = Conv3dBatchNormReLU(256+512, 256, kernel_size)
        self.fc_34 = Conv3dBatchNormReLU(256, 256, kernel_size)

        # 第四层从左到右
        self.fc_41 = Conv3dBatchNormReLU(64, 256, kernel_size)      # maxpooling
        self.fc_42 = Conv3dBatchNormReLU(256, 512, kernel_size)

        self.activation = nn.ReLU()

    def forward_spatial(self, data):
        return {}

    def forward(self, data, spatial_only=False, spectral_only=False, cat_in_last_layer=None):
        
        if spatial_only:
            return self.forward_spatial(data)

        if not spectral_only:
            spatial_data = self.forward_spatial(data)
            for key, value in spatial_data.items():
                data[key] = value
            # data = {**data, **spatial_data}


        x1 = data["pos"]      # 坐标

        x1 = self.fc_12(self.fc_11(x1))   # 64
        x2 = torch.max(x1, dim=2, keepdim=True)[0].expand_as(x1)    # maxpooling
        x2 = self.fc_21(self.fc_22(x2))   # 128
        x3 = torch.max(x2, dim=2, keepdim=True)[0].expand_as(x2)    # maxpooling
        x3 = self.fc_31(self.fc_32(x3))   # 256
        x4 = torch.max(x3, dim=2, keepdim=True)[0].expand_as(x3)  # maxpooling
        x4 = self.fc_41(self.fc_42(x4))   # 512

        x3 = torch.cat([x3, x4], dim=1)   # 256+512
        x3 = self.fc_34(self.fc_33(x3))   # 256
        x2 = torch.cat([x2, x3], dim=1)   # 128+256
        x2 = self.fc_24(self.fc_23(x2))   # 128
        x1 = torch.cat([x1, x2], dim=1)   # 64+128
        x1 = self.fc_14(self.fc_13(x1))   # 256

        x_out = self.activation(self.fc_15(x1))

        return x_out

class Conv3dBatchNormReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super(Conv3dBatchNormReLU, self).__init__()

        # 定义 3D 卷积层
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

        # 定义 BatchNorm3d 层
        self.bn = nn.BatchNorm3d(out_channels)

        # 定义 ReLU 层
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x