import torch
from lightconvpoint.spatial import knn
from lightconvpoint.spatial import knn_angle
from lightconvpoint.spatial import knn_linear
from lightconvpoint.spatial import knn_rscnn
from lightconvpoint.utils.functional import batch_gather
from torch_geometric.data import Data
from networks.decoder.threedunet import ThreeDUnet as TDUnet
import torch.nn as nn
import logging
import numpy as np

class InterpAttentionKHeadsNet(torch.nn.Module):

    def __init__(self, latent_size, out_channels, K=16):
        super().__init__()
        logging.info(f"InterpNet - Simple - K={K}")
        # self.projection_layer = FKAConv(latent_size, latent_size, 16, sampling=None, neighborhood_search=knn, neighborhood_size=16, ratio=1)
        # self.fc1 = torch.nn.Conv2d(latent_size + 3, latent_size, 1)

        # ************************* 3dunet******************************
        # self.unet = TDUnet(latent_size+3, latent_size)
        # ************************* 3dunet******************************

        # self.fc1 = torch.nn.Conv2d(latent_size, latent_size, 1)  # latent+intensity+angle+distance
        self.fc1 = torch.nn.Conv2d(latent_size+3, latent_size, 1)  # latent+intensity+angle+distance
        self.fc2 = torch.nn.Conv2d(latent_size, latent_size, 1)
        self.fc3 = torch.nn.Conv2d(latent_size, latent_size, 1)

        self.fc8 = torch.nn.Conv1d(latent_size, out_channels, 1)
        self.activation = torch.nn.ReLU()

        self.fc_query = torch.nn.Conv2d(latent_size, 64, 1)
        self.fc_value = torch.nn.Conv2d(latent_size, latent_size,1)

        self.k = K


    def forward_spatial(self, data):

        pos = data["pos"]
        pos_non_manifold = data["pos_non_manifold"]  # (1,5000,3)
        # distance = data["distance"]  # 点心距
        # pos_center = data["pos_center"]
        # pos_non_manifold_angle = data["pos_non_manifold_angle"].view(3,1)

        add_batch_dimension_pos = False
        if len(pos.shape) == 2:
            pos = pos.unsqueeze(0)
            add_batch_dimension_pos = True

        add_batch_dimension_non_manifold = False
        if len(pos_non_manifold.shape) == 2:
            pos_non_manifold = pos_non_manifold.unsqueeze(0) # (1,3,1)
            add_batch_dimension_non_manifold = True

        if pos.shape[1] != 3:
            pos = pos.transpose(1,2)

        if pos_non_manifold.shape[1] != 3:
            pos_non_manifold = pos_non_manifold.transpose(1,2) #(1,3,5000)

        indices = knn(pos, pos_non_manifold, self.k)  # pos_non_manifold(1,3,1)  (1,1,64)
        # indices = knn_rscnn(pos, pos_non_manifold, self.k)  # (2,5000,64)
        # indices = knn_angle(pos, distance, pos_center, pos_non_manifold, self.k, 300)  # pos_non_manifold为support points (1,5000,64) 此处num设置为300
        # indices = knn_linear(pos, pos_non_manifold, self.k, 300)  # pos_non_manifold为support points (1,5000,64) 此处num设置为300

        if add_batch_dimension_non_manifold or add_batch_dimension_pos:
            indices = indices.squeeze(0)

        ret_data = {}
        ret_data["proj_indices"] = indices

        return ret_data


    def rscnn(self, data, x):     # x(1,32,5000,64)

        latents = data["latents"]                    # (1,32,646297)
        indices = data["proj_indices"]               # (2,5000,64)

        idx = indices[0, :, :]       # (5000,3)   3为原论文中参数
        dist = indices[1, :, :]      # (5000,3)
        weights = []

        for i in range(idx.shape[0]):
            dist_recip = 1.0 / (dist[i] + 1e-8)  # 反比  tensor(3,)
            norm = torch.sum(dist_recip, dim=0, keepdim=True)
            weight = dist_recip / norm  # 距离反比权重
            # weights.append((torch.tensor(weight, dtype=torch.float32)).clone().detach())
            weights.append(torch.tensor(weight, dtype=torch.float32, device=x.device).clone().detach())

        weights = torch.stack(weights, dim=0) #（5000,64)
        weights_x = torch.zeros_like(x, dtype=torch.float32, device=x.device)

        for i in range(x.shape[2]):         #5000
            for j in range(x.shape[3]):     #64
                for k in range(x.shape[1]): #32
                    weights_x[0,k,i,j] = x[0,k,i,j] * weights[i,j]

        return weights_x


    def forward(self, data, spatial_only=False, spectral_only=False, last_layer=True, return_last_features=False):
        if spatial_only:
            return self.forward_spatial(data)

        if not spectral_only:
            spatial_data = self.forward_spatial(data)
            for key, value in spatial_data.items():
                data[key] = value

        x = data["latents"]                                             # (1,32,5000)
        # indices = data["proj_indices"][:1, :, :].type(torch.int64)    # (1,5000,64)
        indices = data["proj_indices"]                                  # (1,2048,64)
        # kcolor=data["kcolor"]
        kcolor = 3
        color_indices = data["proj_indices"][:,:,:kcolor]                    # (1,2048,5) 计算颜色的邻居点数量
        pos = data["pos"]                                               # (1,3,5000)
        pos_non_manifold = data["pos_non_manifold"]                     # (1,3,2048)
        # intensity = data["pos"][:,:1,:]          # (1,1,646297)
        intensity = data["intensity"]               # (1,3,5000)

        # angle = data["angle"]                        # (1,1,646297)
        # distance = data["distance"]                  # (1,1,646297)
        # pos_non_manifold_addinfo = data["pos_non_manifold_addinfo"]  # (1,5000,3)

        if pos.shape[1] != 3:
            pos = pos.transpose(1,2)

        if pos_non_manifold.shape[1] != 3:
            pos_non_manifold = pos_non_manifold.transpose(1,2)  # (1,3,5000)

        # if pos_non_manifold_addinfo.shape[1] != 3:
        #     pos_non_manifold_addinfo = pos_non_manifold_addinfo.transpose(1,2)  # (1,3,5000)

        x_indice = batch_gather(x, 2, indices)                    # (1,32,5000,64)
        color_x_indice = batch_gather(x, 2, color_indices)  # (1,32,5000,5)
        col_pos = batch_gather(pos, 2, color_indices)
        pos = batch_gather(pos, 2, indices)                # (1,3,5000,64)
        intensity = batch_gather(intensity, 2, color_indices)    # (1,3,2048,5)

        pos_non_manifold = pos_non_manifold.unsqueeze(3)   # (1,3,5000,1)
        pos_sub = pos_non_manifold - pos                   # 差值  (1,3,5000,64)
        col_pos_sub = pos_non_manifold - col_pos

        x = torch.cat([x_indice, pos_sub], dim=1)  # 32

        # *******为颜色计算权重 fun1***********

        col_query = self.fc_query(color_x_indice)
        col_value = self.fc_value(color_x_indice)
        col_attention = torch.nn.functional.softmax(col_query, dim=-1).mean(dim=1)  # （1，5000，64）
        x_indice = torch.matmul(col_attention.unsqueeze(-2), col_value.permute(0, 2, 3, 1)).squeeze(-2)  # （1，5000，32）
        x_indice = x_indice.transpose(1, 2)  # （1，32，5000）
        color = torch.matmul(col_attention.unsqueeze(-2), intensity.permute(0, 2, 3, 1)).squeeze(-2)
        color = color.transpose(1, 2)           # （1，3，5000）
        pos_non_manifold = pos_non_manifold.squeeze(-1)  # (1,3,5000)
        color_pos = torch.cat((pos_non_manifold, color), dim=1)

        # # *******为颜色计算权重 fun2***********
        # col_pos_sub = torch.abs(col_pos_sub.squeeze(0).permute(1, 2, 0))
        # col_dist = torch.norm(col_pos_sub, dim=2)
        # sum_col_dist = torch.sum(col_dist, dim=1)
        # sum_col_dist = sum_col_dist.unsqueeze(1)
        # col_wei = col_dist/sum_col_dist
        # intensity = intensity[:,:1,:,:].squeeze(0).squeeze(0)
        # col_wei = col_wei*intensity
        # sum_col_dist = torch.sum(col_wei, dim=1).unsqueeze(1).expand(-1,3).transpose(0,1).unsqueeze(0)
        # color_pos = torch.cat((pos_non_manifold, color), dim=1)


        # *****************************
        # intensity = batch_gather(intensity, 2, indices)  # (1,1,5000,64)
        # angle = batch_gather(angle, 2, indices)          # (1,1,5000,64)
        # distance = batch_gather(distance, 2, indices)    # (1,1,5000,64)

        # addinfo = torch.cat([intensity,angle,distance],dim=1)  # (1,3,5000,64)
        # pos_non_manifold_addinfo = pos_non_manifold_addinfo.unsqueeze(3)   # (1,3,5000,1)
        # addinfo = pos_non_manifold_addinfo - addinfo          # 差值 (1,3,5000,64)

        # if pos_non_manifold_addinfo.size(2) != addinfo.size(2):
        #     addinfo = pos_non_manifold - pos  # 差值 (1,3,5000,64)
        #     print("pos_non_manifold_addinfo", pos_non_manifold_addinfo.size())
        #     print("addinfo", addinfo.size())
        #     print("pos_non_manifold", pos_non_manifold.size())
        #     print("pos", pos.size())
        # else:
        #     addinfo = pos_non_manifold_addinfo - addinfo  # 差值 (1,3,5000,64)

        # x = torch.cat([x, pos, addinfo], dim=1)

        # ************************* 3dunet******************************
        # x = self.unet(x)
        # ************************* 3dunet******************************

        x = self.activation(self.fc1(x))

        x = self.activation(self.fc2(x))
        x = self.activation(self.fc3(x))  # (1,32,2048,64)

        # x = self.rscnn(data, x)     # rscnn模块

        query = self.fc_query(x)   # （1，64，5000，64）
        value = self.fc_value(x)  # （1，32，5000，64）

        attention = torch.nn.functional.softmax(query, dim=-1).mean(dim=1)     # （1，5000，64）
        x = torch.matmul(attention.unsqueeze(-2), value.permute(0,2,3,1)).squeeze(-2) # （1，5000，32）
        x = x.transpose(1,2)  # （1，32，5000）

        # color = torch.matmul(attention.unsqueeze(-2), intensity.permute(0,2,3,1)).squeeze(-2)
        # color = color.transpose(1, 2)           # （1，3，5000）
        # pos_non_manifold = pos_non_manifold.squeeze(-1)  # (1,3,5000)
        # color_pos = torch.cat((pos_non_manifold, color), dim=1)
        
        if return_last_features:
            xout = self.fc8(x)
            return xout, x

        if last_layer:
            x = self.fc8(x)

        # return x
        # return x, color
        return x, color_pos


class Conv3dBatchNormReLU(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()


        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)   # 定义 3D 卷积层
        self.bn = nn.BatchNorm3d(out_channels)       # 定义 BatchNorm3d 层
        self.relu = nn.ReLU(inplace=True)      # 定义 ReLU 层

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

        

 
