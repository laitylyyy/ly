import torch
from scipy.spatial import KDTree
import numpy as np
from sklearn.linear_model import RANSACRegressor

def knn(points, support_points, K, neighbors_indices=None):   # k：64 points：（1，3，646297）support points (1,3,5000)

    if neighbors_indices is not None:
        return neighbors_indices

    if K > points.shape[2]:
        K = points.shape[2]
    pts = points.cpu().detach().transpose(1,2).numpy().copy()   # (1,646297,3)
    s_pts = support_points.cpu().detach().transpose(1,2).numpy().copy()   # (1,1,3)  (1,5000,3)
    n = pts.shape[1]    # 646297
    indices = []
    for i in range(pts.shape[0]):

        tree = KDTree(pts[i])
        _, indices_ = tree.query(s_pts[i], k=K)    # (5000,64)
        indices.append(torch.tensor(indices_, dtype=torch.long))

    indices = torch.stack(indices, dim=0)

    if K==1:
        indices = indices.unsqueeze(2)
    return indices.to(points.device)

def knn_rscnn(points, support_points, K, neighbors_indices=None):   # k：64 points：（1，3，646297）support points (1,3,5000)

    if neighbors_indices is not None:
        return neighbors_indices

    if K > points.shape[2]:
        K = points.shape[2]

    pts = points.cpu().detach().transpose(1,2).numpy().copy()   # (1,646297,3)
    s_pts = support_points.cpu().detach().transpose(1,2).numpy().copy()   # (1,1,3)  (1,5000,3)
    indices = []
    dists = []
    for i in range(pts.shape[0]):
        tree = KDTree(pts[i])
        dist, indices_ = tree.query(s_pts[i], k=K)    # (5000,64)
        indices.append(torch.tensor(indices_, dtype=torch.long))  # (5000,64)
        dists.append(torch.tensor(dist, dtype=torch.float32))
    indices = torch.stack(indices, dim=0)   # （1，5000，64）
    dists = torch.stack(dists, dim=0)       # （1，5000，64）
    indices_dists = torch.cat([indices, dists], dim=0)

    if K==1:
        indices = indices.unsqueeze(2)

    # 按照dim = 0上第二个特征从小到大排序
    indices_dists_sorted, _ = torch.sort(indices_dists, dim=1, descending=False)  # (2,5000,64)

    return indices_dists_sorted.to(points.device)

def knn_angle(points, distance, pos_center, support_points, K, num, neighbors_indices=None):
    """
       隧道壁knn限制点心距

       Args:
           points (torch.Tensor): 1x3xN的张量，表示N个点的xyz坐标
           distance(torch.Tensor):1xN的张量，表示N个点的点心距
           pos_center(torch.Tensor):4xN的张量，表示N个点所在截面圆参数
           support_points(torch.Tensor):1x3xM的张量，表示M个点需要寻找knn
           K(int):knn的邻居点数
           num (int): 初始邻居点数

       Returns:
           result_tensor[torch.Tensor]: 1xMxK的张量，每个support_points的邻居点索引
       """

    if neighbors_indices is not None:
        return neighbors_indices

    if K > points.shape[2]:
        K = points.shape[2]

    if len(distance.shape) == 2:
        distance = distance.unsqueeze(0)

    if len(pos_center.shape) == 2:
        pos_center = pos_center.unsqueeze(0)

    print("distance", distance.shape)
    print("pos_center", pos_center.shape)
    pts = points.cpu().detach().transpose(1,2).numpy().copy()   # （1，64629，3）
    # s_pts = support_points.cpu().detach().transpose(1,2).numpy().copy()   # （1，1，3）     (1,5000,3)
    distance = distance.cpu().detach().transpose(1, 2).numpy().copy()  # （1，64629，1）
    pos_center = pos_center.cpu().detach().transpose(1, 2).numpy().copy()  # （1，64629，4）
    print("distance", distance.shape)
    print("pos_center", pos_center.shape)

    result_tensor = torch.zeros((support_points.shape[0], support_points.shape[2], K), dtype=support_points.dtype)

    for j in range(support_points.shape[2]):    # （1，3，5000）
        s_pts_j = support_points[:, :, j].unsqueeze(1).cpu().detach().numpy().copy()
        indices = []
        indices_nearest = []

        for i in range(pts.shape[0]):
            tree = KDTree(pts[i])
            _, indices_ = tree.query(s_pts_j[i], num)  # (1,300)
            dist, indices_nearest_ = tree.query(s_pts_j[i], 1)  # (1，)
            indices.append(torch.tensor(indices_, dtype=torch.long))

        indices = torch.stack(indices, dim=0)  # (1,1,300)

        print("indices_nearest_", indices_nearest_.shape)
        center = pos_center[:, indices_nearest_, :]  # (1,1,4)

        spt_distance = np.sqrt(np.sum(np.square(s_pts_j - center[:, :, :3]), axis=-1))  # (1,1)

        # 将indice转换为Numpy数组，并将形状从（1，1，64）变为（64，）
        indice = indices[0, 0, :]  # （300，）
        indice = indice.numpy().reshape(-1)  # （300，）
        # 从feature中提取对应的值
        distance_i = distance[0, :, 0]  # (646297,)
        selected_distance = distance_i[indice]  # (300,)
        # 存储结果
        dist_result = np.column_stack((indice, selected_distance))  # (300,2)

        dist_result[:, 1] = torch.abs(torch.from_numpy(dist_result[:, 1]) - spt_distance)  # (300,2)
        # 按照第二列从小到大排序
        result = dist_result[dist_result[:, 1].argsort()]  # (300,2)
        # 取前64个
        result = result[:K]  # (64,2)

        # 将第一列输出到(1, 1, k)的tensor变量中
        result_t = torch.from_numpy(result[:, 0]).reshape((1, 1, K))  # (1,1,64)
        result_tensor[:, j, :] = torch.from_numpy(result_t.detach().numpy())
        result_tensor = result_tensor.to(torch.int64)

    if K == 1:
        result_tensor = result_tensor.unsqueeze(2)

    return result_tensor.to(points.device)


def ransac_line_fit(points):
    """
    使用RANSAC算法拟合点集所在直线

    Args:
        points (torch.Tensor): 1xNx4的张量，表示N个点的 index + xyz 坐标

    Returns:
        result[torch.Tensor]: Nx5的张量 index + xyz + dist
    """

    index = points[:, :, :1]  # 取出特征值  （1，300，1）
    xyz = points[:, :, 1:]  # 取出xyz坐标   （1，300，3）

    # 转为二维数组
    index = index.squeeze(dim=0).numpy()  #  （300，1）
    X = xyz.squeeze().numpy()

    # 使用RANSACRegressor拟合直线
    ransac = RANSACRegressor(random_state=0)
    ransac.fit(X, X[:, 0])

    # 得到拟合直线的参数
    a, b, c = ransac.estimator_.coef_

    # 得到每个点距离该直线的误差
    distances = ransac.estimator_.predict(X) - X[:, 0]
    distances = np.abs(distances)

    # 将原始数据和误差组合输出
    result = np.concatenate((index, X, distances[:, None]), axis=1)
    result = torch.from_numpy(result)    # (300,5)

    # print(result.shape)  # 输出结果的形状：torch.Size([1, 300, 5])  index+X+distances

    return result


def knn_linear(points, support_points, K, num, neighbors_indices=None):
    """
       内部要素限制线性

       Args:
           points (torch.Tensor): 1x4xN的张量，表示N个点的xyz坐标
           support_points(torch.Tensor):1x3xM的张量，表示M个点需要寻找knn
           K(int):knn的邻居点数
           num (int): 初始邻居点数

       Returns:
           result_tensor[torch.Tensor]: 1xMxK的张量，每个support_points的邻居点索引
       """

    if neighbors_indices is not None:
        return neighbors_indices

    if K > points.shape[2]:
        K = points.shape[2]

    pts = points.cpu().detach().transpose(1,2).numpy().copy()   # （1，64629，3）
    # s_pts = support_points.cpu().detach().transpose(1,2).numpy().copy()   # （1，1，3）     (1,5000,3)

    result_tensor = torch.zeros((support_points.shape[0], support_points.shape[2], K), dtype=support_points.dtype)

    for j in range(support_points.shape[2]):    # （1，3，5000）
        s_pts_j = support_points[:, :, j].unsqueeze(1).cpu().detach().numpy().copy()
        indices = []

        for i in range(pts.shape[0]):
            tree = KDTree(pts[i])
            _, indices_ = tree.query(s_pts_j[i], num)  # (1,300)
            indices.append(torch.tensor(indices_, dtype=torch.long))
        indices = torch.stack(indices, dim=0)  # (1,1,300)

        indices_pts = torch.zeros(1, 300, 4)  # 创建大小为（1，300，4）的张量，用于保存索引值和对应点的坐标信息
        for i in range(300):
            index = indices[:, :, i]  # 获取索引值
            point_index = pts[:, index, :]  # 获取对应点的坐标信息
            point_index = torch.from_numpy(point_index)  # 将Numpy数组转换为张量
            data = torch.cat((index, point_index), dim=1)  # 将索引值和对应点的坐标信息拼接在一起   (1,4)
            indices_pts[:, i, :] = data.unsqueeze(1)  # 将拼接后的信息保存到indices_pts中  (1，300，4) index+pos

        result_ranc = ransac_line_fit(indices_pts)     # (300,5)

        # 按照第二列从小到大排序
        result = result_ranc[result_ranc[:, 1].argsort()]  # (300,2)
        # 取前64个
        result = result[:K]  # (64,2)

        # 将第一列输出到(1, 1, k)的tensor变量中
        result_t = result[:, 0].reshape((1, 1, K))  # (1,1,64)
        result_tensor[:, j, :] = torch.from_numpy(result_t.detach().numpy())
        result_tensor = result_tensor.to(torch.int64)

    if K == 1:
        result_tensor = result_tensor.unsqueeze(2)

    return result_tensor.to(points.device)

def knn_magiccube(color_tmp , color_volume_pos, k):   # k：64 points：（1，3，646297）support points (1,3,5000)
    """
          根据体素索引查找邻居点

          Args:
              color_tmp (torch.Tensor): 3x的张量，表示每个节点所在的体素索引
              color_volume_pos(torch.Tensor):M*N*K*10*2 的张量，表示已知体素的颜色
              K(int):>=此数邻居点数

          Returns:
              result_tensor[torch.Tensor]: 1xMxK的张量，每个support_points的邻居点索引
          """
    color_tmp_x, color_tmp_y, color_tmp_z = color_tmp
    bound_x = color_volume_pos.shape[0]
    bound_y = color_volume_pos.shape[1]
    bound_z = color_volume_pos.shape[2]

    index_list = []  # 存储索引的list

    if color_volume_pos[color_tmp_x, color_tmp_y, color_tmp_z, 0, 0] != -100:
        index_list.append(color_volume_pos[color_tmp_x, color_tmp_y, color_tmp_z, 0, 1])
        index_list.append(color_volume_pos[color_tmp_x, color_tmp_y, color_tmp_z, 0, 1])
        index_list.append(color_volume_pos[color_tmp_x, color_tmp_y, color_tmp_z, 0, 1])
        return color_volume_pos[color_tmp_x, color_tmp_y, color_tmp_z, 0, 0], index_list

    k_count = 0        # 记录当前点数
    layer_count = 0    # 记录魔方外面层数
    color_sum = 0        # 颜色值累加

    while k_count <= k:

        layer_count += 1# 如果第一层外面的点数不够，则层数增加，所有参数重置
        color_sum = 0
        k_count = 0
        index_list=[]

        for i in range(-layer_count, layer_count + 1):
            for j in range(-layer_count, layer_count + 1):
                for p in range(-layer_count, layer_count + 1):

                    if (color_tmp_x+i)<0 or (color_tmp_x+i)>=bound_x or (color_tmp_y+j)<0 or (color_tmp_y+j)>=bound_y or(color_tmp_z+p)<0 or (color_tmp_z+p)>=bound_z:
                        continue
                    for q in range(color_volume_pos.shape[3]):
                        if color_volume_pos[color_tmp_x+i, color_tmp_y+j, color_tmp_z+p,q,0] != -100:
                            color_sum += color_volume_pos[color_tmp_x+i, color_tmp_y+j, color_tmp_z+p,q,0]
                            index_list.append(color_volume_pos[color_tmp_x+i, color_tmp_y+j, color_tmp_z+p,q,1])
                            k_count += 1
                            if k_count > k:
                                return color_sum / k_count, index_list
                        else:
                            break
    return color_sum/k_count, index_list


def knn_magiccube_pos(color_tmp , color_volume_pos, k):   # k：64 points：（1，3，646297）support points (1,3,5000)
    """
          根据体素索引查找邻居点

          Args:
              color_tmp (torch.Tensor): 3x的张量，表示每个节点所在的体素索引
              color_volume_pos(torch.Tensor):M*N*K的张量，表示已知体素的颜色
              K(int):>=此数邻居点数

          Returns:
              result_tensor[torch.Tensor]: 1xMxK的张量，每个support_points的邻居点索引
          """
    color_tmp_x, color_tmp_y, color_tmp_z = color_tmp
    bound_x = color_volume_pos.shape[0]
    bound_y = color_volume_pos.shape[1]
    bound_z = color_volume_pos.shape[2]

    if color_volume_pos[color_tmp_x, color_tmp_y, color_tmp_z] != 0:
        return color_volume_pos[color_tmp_x, color_tmp_y, color_tmp_z]

    k_count = 0        # 记录当前点数
    layer_count = 0    # 记录魔方外面层数
    color_sum = 0        # 颜色值累加

    while k_count <= k:

        # if k_count != 0:  # 如果第一层外面的点数不够，则层数增加，所有参数重置
        #     layer_count += 1
        #     color_sum = 0
        #     k_count = 0

        layer_count += 1# 如果第一层外面的点数不够，则层数增加，所有参数重置
        color_sum = 0
        k_count = 0


        for i in range(-layer_count, layer_count + 1):
            for j in range(-layer_count, layer_count + 1):
                for p in range(-layer_count, layer_count + 1):

                    if (color_tmp_x+i)<0 or (color_tmp_x+i)>=bound_x or (color_tmp_y+j)<0 or (color_tmp_y+j)>=bound_y or(color_tmp_z+p)<0 or (color_tmp_z+p)>=bound_z:
                        continue

                    if color_volume_pos[color_tmp_x+i, color_tmp_y+j, color_tmp_z+p] != 0:
                        color_sum += color_volume_pos[color_tmp_x+i, color_tmp_y+j, color_tmp_z+p]
                        k_count += 1
    return color_sum/k_count



