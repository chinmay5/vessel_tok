import copy
import glob
import math
from typing import Optional, Tuple

import re
import pyvista as pv
import torch.nn as nn
import torch.nn.functional as F
from time import time
import numpy as np
import os
import torch
from tqdm import tqdm

from environment_setup import load_config, PROJECT_ROOT_DIR, get_label_from_cateogory_name, category_id_to_name
from implicit_fn_attempt.im_dataset.sampling_utils import load_scaled_vtp
from utils.file_utils import load_pickle
from pytorch3d.ops import sample_farthest_points as fps3d


def timeit(tag, t):
    print("{}: {}s".format(tag, time() - t))
    return time()

def pc_normalize(pc):
    l = pc.shape[0]
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
    pc = pc / m
    return pc

def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.

    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst

    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def index_points(points, idx):
    """

    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids


def query_ball_point(radius, nsample, xyz, new_xyz):
    """
    Input:
        radius: local region radius
        nsample: max sample number in local region
        xyz: all points, [B, N, 3]
        new_xyz: query points, [B, S, 3]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx


def sample_and_group(npoint, radius, nsample, xyz, points, returnfps=False):
    """
    Input:
        npoint:
        radius:
        nsample:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, npoint, nsample, 3]
        new_points: sampled points data, [B, npoint, nsample, 3+D]
    """
    B, N, C = xyz.shape
    S = npoint
    fps_idx = farthest_point_sample(xyz, npoint) # [B, npoint, C]
    new_xyz = index_points(xyz, fps_idx)
    idx = query_ball_point(radius, nsample, xyz, new_xyz)
    grouped_xyz = index_points(xyz, idx) # [B, npoint, nsample, C]
    grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)

    if points is not None:
        grouped_points = index_points(points, idx)
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1) # [B, npoint, nsample, C+D]
    else:
        new_points = grouped_xyz_norm
    if returnfps:
        return new_xyz, new_points, grouped_xyz, fps_idx
    else:
        return new_xyz, new_points


def sample_and_group_all(xyz, points):
    """
    Input:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, 1, 3]
        new_points: sampled points data, [B, 1, N, 3+D]
    """
    device = xyz.device
    B, N, C = xyz.shape
    new_xyz = torch.zeros(B, 1, C).to(device)
    grouped_xyz = xyz.view(B, 1, N, C)
    if points is not None:
        new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
    else:
        new_points = grouped_xyz
    return new_xyz, new_points


class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp, group_all):
        super(PointNetSetAbstraction, self).__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel
        self.group_all = group_all

    def forward(self, xyz, points):
        """
        Input:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
        Return:
            new_xyz: sampled points position data, [B, C, S]
            new_points_concat: sample points feature data, [B, D', S]
        """
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        if self.group_all:
            new_xyz, new_points = sample_and_group_all(xyz, points)
        else:
            new_xyz, new_points = sample_and_group(self.npoint, self.radius, self.nsample, xyz, points)
        # new_xyz: sampled points position data, [B, npoint, C]
        # new_points: sampled points data, [B, npoint, nsample, C+D]
        new_points = new_points.permute(0, 3, 2, 1) # [B, C+D, nsample,npoint]
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points =  F.relu(bn(conv(new_points)), inplace=True)

        new_points = torch.max(new_points, 2)[0]
        new_xyz = new_xyz.permute(0, 2, 1)
        return new_xyz, new_points


class PointNetSetAbstractionMsg(nn.Module):
    def __init__(self, npoint, radius_list, nsample_list, in_channel, mlp_list):
        super(PointNetSetAbstractionMsg, self).__init__()
        self.npoint = npoint
        self.radius_list = radius_list
        self.nsample_list = nsample_list
        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()
        for i in range(len(mlp_list)):
            convs = nn.ModuleList()
            bns = nn.ModuleList()
            last_channel = in_channel + 3
            for out_channel in mlp_list[i]:
                convs.append(nn.Conv2d(last_channel, out_channel, 1))
                bns.append(nn.BatchNorm2d(out_channel))
                last_channel = out_channel
            self.conv_blocks.append(convs)
            self.bn_blocks.append(bns)

    def forward(self, xyz, points):
        """
        Input:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
        Return:
            new_xyz: sampled points position data, [B, C, S]
            new_points_concat: sample points feature data, [B, D', S]
        """
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        B, N, C = xyz.shape
        S = self.npoint
        new_xyz = index_points(xyz, farthest_point_sample(xyz, S))
        new_points_list = []
        for i, radius in enumerate(self.radius_list):
            K = self.nsample_list[i]
            group_idx = query_ball_point(radius, K, xyz, new_xyz)
            grouped_xyz = index_points(xyz, group_idx)
            grouped_xyz -= new_xyz.view(B, S, 1, C)
            if points is not None:
                grouped_points = index_points(points, group_idx)
                grouped_points = torch.cat([grouped_points, grouped_xyz], dim=-1)
            else:
                grouped_points = grouped_xyz

            grouped_points = grouped_points.permute(0, 3, 2, 1)  # [B, D, K, S]
            for j in range(len(self.conv_blocks[i])):
                conv = self.conv_blocks[i][j]
                bn = self.bn_blocks[i][j]
                grouped_points =  F.relu(bn(conv(grouped_points)), inplace=True)
            new_points = torch.max(grouped_points, 2)[0]  # [B, D', S]
            new_points_list.append(new_points)

        new_xyz = new_xyz.permute(0, 2, 1)
        new_points_concat = torch.cat(new_points_list, dim=1)
        return new_xyz, new_points_concat


class PointNetFeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        super(PointNetFeaturePropagation, self).__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        """
        Input:
            xyz1: input points position data, [B, C, N]
            xyz2: sampled input points position data, [B, C, S]
            points1: input points data, [B, D, N]
            points2: input points data, [B, D, S]
        Return:
            new_points: upsampled points data, [B, D', N]
        """
        xyz1 = xyz1.permute(0, 2, 1)
        xyz2 = xyz2.permute(0, 2, 1)

        points2 = points2.permute(0, 2, 1)
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)
        else:
            dists = square_distance(xyz1, xyz2)
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]  # [B, N, 3]

            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm
            interpolated_points = torch.sum(index_points(points2, idx) * weight.view(B, N, 3, 1), dim=2)

        if points1 is not None:
            points1 = points1.permute(0, 2, 1)
            new_points = torch.cat([points1, interpolated_points], dim=-1)
        else:
            new_points = interpolated_points

        new_points = new_points.permute(0, 2, 1)
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)), inplace=True)
        return new_points


class PointNetClsModel(nn.Module):
    def __init__(self,num_class,normal_channel=True):
        super(PointNetClsModel, self).__init__()
        self.cfg = load_config()
        in_channel = 3 if normal_channel else 0
        self.normal_channel = normal_channel
        self.sa1 = PointNetSetAbstractionMsg(512, [0.1, 0.2, 0.4], [16, 32, 128], in_channel,[[32, 32, 64], [64, 64, 128], [64, 96, 128]])
        self.sa2 = PointNetSetAbstractionMsg(128, [0.2, 0.4, 0.8], [32, 64, 128], 320,[[64, 64, 128], [128, 128, 256], [128, 128, 256]])
        self.sa3 = PointNetSetAbstraction(None, None, None, 640 + 3, [256, 512, 1024], True)
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(256, num_class)

    def forward(self, xyz, is_feature_extractor):
        B, _, _ = xyz.shape
        if self.normal_channel:
            norm = xyz[:, 3:, :]
            xyz = xyz[:, :3, :]
        else:
            norm = None
        l1_xyz, l1_points = self.sa1(xyz, norm)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        x = l3_points.view(B, 1024)
        if is_feature_extractor:
            return x
        x = self.drop1(F.relu(self.bn1(self.fc1(x)), inplace=True))
        x = self.drop2(F.relu(self.bn2(self.fc2(x)), inplace=True))
        x = self.fc3(x)
        x = F.log_softmax(x, -1)
        return x,l3_points


#################################################################################################################
# The dataset class
class CenterlineDataset(torch.utils.data.Dataset):
    def __init__(self, split, N=2048, jitter_std=0.001):
        self.base_location = os.path.join(PROJECT_ROOT_DIR, "implicit_fn_attempt", "im_dataset", "individual_datasets")
        self.data = load_pickle(os.path.join(self.base_location, f"{split}_combined_files.pkl"))  # train_im_files.pkl
        self.split = split
        self.N = N
        self.jitter_std = jitter_std
        self.cfg = load_config()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        filename = self.data[idx]
        graph = load_scaled_vtp(os.path.join(self.cfg.setup.ALL_CENTERLINES_PATH, filename))
        points = copy.deepcopy(graph.points)
        # Get the class label from the filename
        label = self.get_category_label_from_filename(os.path.basename(filename))
        # Now loading the appropriate number of points and normalizing
        points = torch.as_tensor(points, dtype=torch.float32)
        if points.shape[0] >= self.N:
            idx = self.farthest_point_sample(points, self.N)
            points = points[idx]
        else:
            # upsample, then optional FPS to improve coverage
            points = self.upsample_with_replacement(points, self.N)
        # Let us also apply some random rotation to the training split
        if self.split == "train":
            R = self.get_rotation_matrix(angle_range=(-15.0, 15.0))
            # sanity (optional): R @ R^T ≈ I
            assert torch.allclose(R @ R.T, torch.eye(3), atol=1e-7), f"Rotation matrix should be orthogonal.\n Value is {R @ R.T}"
            # Apply
            points = points @ R.T
        
        return {"points": torch.as_tensor(points, dtype=torch.float32), "label": label}

    @staticmethod
    def get_category_label_from_filename(filename):
        # Another utility function to extract the category label from the filename
        def get_name_from_alphanumeric(filename):
            # ^           start of string
            # ([A-Za-z]+) capture one or more letters
            # (?=\d*$)    only if followed by zero or more digits until end
            m = re.match(r'^([A-Za-z]+)(?=\d*$)', filename)
            return m.group(1) if m else None  # fall back to whole string if no match

        label = get_name_from_alphanumeric(filename.split("_")[0].lower())
        if label is None:
            raise ValueError(f"Invalid filename {filename} for category label extraction.")
        return get_label_from_cateogory_name(label)

    @staticmethod
    def farthest_point_sample(x, n_samples):
        """
        x: [P, 3] -> idx: [n_samples]
        Uses PyTorch3D if available, else falls back to random sampling.
        """
        P = x.shape[0]
        if P > n_samples:
            # fps3d expects [B,P,3]
            pts = x.unsqueeze(0)
            y, idx = fps3d(pts, K=n_samples)  # y: [1,N,3], idx: [1,N]
            return idx[0]
        # if P < n_samples, we'll handle outside
        return torch.arange(P)

    @staticmethod
    def upsample_with_replacement(x, target_n):
        """
        x: [P, D] -> [target_n, D]
        Repeats rows with replacement; add tiny jitter to XYZ if present.
        """
        P = x.shape[0]
        idx = torch.randint(0, P, (target_n - P,), device=x.device)
        x_up = torch.cat([x, x[idx]], dim=0)  # [target_n, D]
        return x_up

    @staticmethod
    def get_rotation_matrix(angle_range):
        # 1) Random Euler angles for X, Y, Z axes
        # 1) Sample random Euler angles for X, Y, Z rotations
        angles_deg = np.random.uniform(low=angle_range[0], high=angle_range[1], size=3)
        angles = angles_deg * (math.pi / 180.0)
        cx, sx = np.cos(angles[0]), np.sin(angles[0])
        cy, sy = np.cos(angles[1]), np.sin(angles[1])
        cz, sz = np.cos(angles[2]), np.sin(angles[2])
        # 2) Build the three rotation matrices
        Rx = np.array([[1, 0, 0],
                        [0, cx, -sx],
                        [0, sx, cx]])
        Ry = np.array([[cy, 0, sy],
                        [0, 1, 0],
                        [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0],
                        [sz, cz, 0],
                        [0, 0, 1]])
        # 3) Combine them: first Rx, then Ry, then Rz
        rotation_matrix = Rz @ Ry @ Rx
        return torch.as_tensor(rotation_matrix, dtype=torch.float32)

##################################################################################################################

# The training code for the model

def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    criterion = nn.NLLLoss()
    for batch in tqdm(dataloader):
        points = batch['points'].to(device)  # [B, N, 3]
        points = points.permute(0, 2, 1)  # [B, 3, N]
        label = batch['label'].to(device)    # [B]
        optimizer.zero_grad()
        pred, _ = model(points, is_feature_extractor=False)  # [B, num_classes]
        loss = criterion(pred, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(dataloader)
    return avg_loss


def eval_one_epoch(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    criterion = nn.NLLLoss()
    with torch.no_grad():
        for batch in tqdm(dataloader):
            points = batch['points'].to(device)  # [B, N, 3]
            points = points.permute(0, 2, 1)  # [B, 3, N]
            label = batch['label'].to(device)    # [B]
            pred, _ = model(points, is_feature_extractor=False)  # [B, num_classes]
            loss = criterion(pred, label)
            total_loss += loss.item()
            pred_choice = pred.max(1)[1]
            correct += pred_choice.eq(label).sum().item()
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / (len(dataloader.dataset))
    return avg_loss, accuracy

def main():
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(category_id_to_name.keys())

    train_dataset = CenterlineDataset(split="train", N=2048, jitter_std=0.01)
    val_dataset = CenterlineDataset(split="val", N=2048, jitter_std=0.0)

    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)

    model = PointNetClsModel(num_class=num_classes, normal_channel=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 100
    best_val_loss = float("inf")
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        train_loss = train_one_epoch(model, train_dataloader, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}")
        val_loss, val_accuracy = eval_one_epoch(model, val_dataloader, device)
        print(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(cfg.setup.GRAPH_POS_CACHE_DIR, "best_point_net_model.pth"))
            print("Saved Best Model")

    # Now we load the best model and run it on the test set.
    test_dataset = CenterlineDataset(split="test", N=2048, jitter_std=0.0)
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    model.load_state_dict(torch.load(os.path.join(cfg.setup.GRAPH_POS_CACHE_DIR, "best_point_net_model.pth")))
    test_loss, test_accuracy = eval_one_epoch(model, test_dataloader, device)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")

if __name__ == "__main__":
    # main()
    model = PointNetClsModel(num_class=4, normal_channel=False)
    print(model)