import numpy as np
import os
import pyvista as pv
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from functools import wraps
from pytorch3d.ops import sample_farthest_points
from timm.models.layers import DropPath
from torch import nn, einsum
from torch_cluster import fps
from typing import Tuple, List, Union, Dict, Optional

# from implicit_fn_attempt.im_models.linear_attn import PerformerAttention


def fps_batch_with_mask(xyz: torch.Tensor, mask: torch.Tensor, M: int, deterministic_fps: bool, cfg=None,
                        extra_data=None) -> Tuple[torch.Tensor, Union[torch.Tensor, None]]:
    """
    A utility function that will perform the FPS sampling same as torch_cluster version
    but, on individual samples. Would be a bit slower but,
    unfortunately, there is no other neat way of handling the FPS sampling over batches with masks.
    xyz:  (B, N, 3) float tensor
    mask: (B, N)    bool tensor, False=real, True=pad
    M:  int   The number of points to sample from PC
    deterministic_fps: bool, if True, will use the deterministic FPS sampling
    returns:
       sampled_xyz: (B, M, 3)
    """
    # print("Performing FPS with mask")
    random_start = not deterministic_fps  # If deterministic, we do not want to randomize the start point
    B, N, _ = xyz.shape

    sampled_pc = []
    for b in range(B):
        pts = xyz[b]  # (N,3)
        m = mask[b]  # (N,)
        # invert masks so that we can use them as indices
        valid_mask = ~m
        real = pts[valid_mask]  # (n_i,3), only real points
        points = perform_fps(total_sample_points=M, batch_idx=b, cfg=cfg, extra_data=extra_data,
                             random_start=random_start, real=real)
        sampled_pc.append(points.squeeze(0))  # Remove batch dimension

    # return combine_points_with_masks(sampled_pc=sampled_pc,
    #                                  max_num_points=max_num_points,
    #                                  B=B)
    return torch.stack(sampled_pc, dim=0), None


def perform_fps(total_sample_points, batch_idx, cfg, extra_data, random_start, real):
    """
    A utility function that will perform FPS sampling. It can use either the base method, or the modified version
    depending upon the configurations.
    :param total_sample_points: Total number of points the FPS routine should produce
    :param batch_idx: Batch dimension
    :param cfg: Omegaconf configuration object
    :param extra_data: Dictionary with extra data, such as bifurcation indices and bifurcation masks
    :param random_start: Used in the default FPS to decide on random start point.
    :param real: The data elements that are actual data points.
    :return:
    """
    # if cfg.im_configs.training.use_custom_fps:
    #     # Get hold of the seed points indices
    #     bifurcation_indices = extra_data['bifurcation_indices'][batch_idx].to(real.device)  # (S,)
    #     bifurcation_masks = extra_data['bifurcation_masks'][batch_idx].to(real.device)  # (S,)
    #     seed_points_indices = bifurcation_indices[
    #         ~bifurcation_masks]  # (S',) where S' is the number of valid seed points
    #     start_length = torch.tensor([seed_points_indices.shape[0]]).to(
    #         real.device)  # This is the number of seed points we have
    #     remaining_points = torch.tensor([total_sample_points - seed_points_indices.shape[0]]).to(
    #         real.device)  # We want a total of M points
    #     points, _ = sample_farthest_points(points=real.unsqueeze(0), K=remaining_points,
    #                                        start_idxs=seed_points_indices.unsqueeze(0),
    #                                        start_length=start_length)
    # else:
    points, _ = sample_farthest_point_safe(random_start, real, total_sample_points)  # Batch dimension is needed
    return points


def sample_farthest_point_safe(random_start, real, total_sample_points):
    if real.shape[0] <= total_sample_points:
        # We have less number of points than needed by FPS. We return all the points verbatim.
        return real, None
    return sample_farthest_points(points=real.unsqueeze(0), K=total_sample_points,
                                  random_start_point=random_start)


def combine_points_with_masks(sampled_pc: List[torch.Tensor], max_num_points: int, B: int) -> Tuple[
    torch.Tensor, torch.Tensor]:
    # Compute mask and padded tensor
    padded_point_cloud = torch.zeros(B, max_num_points, 3, device=sampled_pc[0].device)
    padding_mask = torch.ones(B, max_num_points, dtype=torch.bool, device=padded_point_cloud.device)  # True=pad
    for i, pts in enumerate(sampled_pc):
        padded_point_cloud[i, :pts.shape[0]] = pts
        padding_mask[i, :pts.shape[0]] = False
    return padded_point_cloud, padding_mask  # (B, M, 3)


def perform_fps_unmasked(B: int, D: int, N: int, pc: torch.Tensor, num_latents: int) -> torch.Tensor:
    """
    Perform FPS on the point cloud. The baseline implementation with no changes to the FPS algorithm.
    :param B:
    :param D:
    :param N:
    :param pc:
    :param num_inputs:
    :return:
    """
    # The snippet obtained from baseline code
    ratio = 0.25
    print("Using default FPS with ratio:", ratio)

    ###### fps
    flattened = pc.view(B * N, D)
    batch = torch.arange(B).to(pc.device)
    batch = torch.repeat_interleave(batch, N)
    pos = flattened

    idx = fps(pos, batch, ratio=ratio)
    sampled_pc = pos[idx]
    sampled_pc = sampled_pc.view(B, -1, 3)
    return sampled_pc


def exists(val):
    return val is not None


def default(val, d):
    return val if exists(val) else d


def cache_fn(f):
    cache = None

    @wraps(f)
    def cached_fn(*args, _cache=True, **kwargs):
        if not _cache:
            return f(*args, **kwargs)
        nonlocal cache
        if cache is not None:
            return cache
        cache = f(*args, **kwargs)
        return cache

    return cached_fn


class PreNorm(nn.Module):
    def __init__(self, dim, fn, context_dim=None):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(context_dim) if exists(context_dim) else None

    def forward(self, x, **kwargs):
        x = self.norm(x)

        if exists(self.norm_context):
            context = kwargs['context']
            normed_context = self.norm_context(context)
            kwargs.update(context=normed_context)

        return self.fn(x, **kwargs)


class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, drop_path_rate=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            GEGLU(),
            nn.Linear(dim * mult, dim)
        )

        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(self, x):
        return self.drop_path(self.net(x))


class Attention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, drop_path_rate=0.0, cfg=None):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)
        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim)

        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()
        assert cfg is not None, "Make sure to update API to provide the configurations"
        self.cfg = cfg

    def forward(
        self,
        x,
        context=None,
        context_mask=None,   # 1/True to mask, 0/False to keep
        query_mask=None,     # [B, N_q] True to ignore a query row
        return_attn_weights=False,
        spatial_mask=None    # [B, N_q, N_k] True where attention is disallowed
    ):
        h = self.heads

        # Q, K, V
        q = self.to_q(x)
        context = default(context, x)
        k, v = self.to_kv(context).chunk(2, dim=-1)

        # [B, N, H*D] -> [(B*H), N, D]
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))

        # similarity
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        max_neg_value = -torch.finfo(sim.dtype).max

        # ---- masks (all optional) ----

        # context/key mask: [B, N_k] or broadcastable -> mask columns
        if context_mask is not None:
            cm = rearrange(context_mask, 'b ... -> b (...)').to(torch.bool)
            cm = repeat(cm, 'b j -> (b h) () j', h=h)
            sim = sim.masked_fill(cm, max_neg_value)

        # query mask: [B, N_q] -> mask rows
        if query_mask is not None:
            qm = rearrange(query_mask, 'b ... -> b (...)').to(torch.bool)
            qm = repeat(qm, 'b i -> (b h) i ()', h=h)
            sim = sim.masked_fill(qm, max_neg_value)

        # spatial mask: [B, N_q, N_k]
        if spatial_mask is not None:
            sm = repeat(spatial_mask.to(torch.bool), 'b i j -> (b h) i j', h=h)
            sim = sim.masked_fill(sm, max_neg_value)

        # attention
        attn = sim.softmax(dim=-1)
        # rows fully masked -> NaNs; zero them out (matches prior branch behavior)
        attn = torch.nan_to_num(attn, nan=0.0)

        # weighted sum and merge heads
        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)

        out = self.drop_path(self.to_out(out))
        if return_attn_weights:
            return out, attn
        return out


class PointEmbed(nn.Module):
    def __init__(self, hidden_dim=48, dim=128):
        super().__init__()

        assert hidden_dim % 6 == 0

        self.embedding_dim = hidden_dim
        e = torch.pow(2, torch.arange(self.embedding_dim // 6)).float() * np.pi
        e = torch.stack([
            torch.cat([e, torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6), e,
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6), e]),
        ])
        self.register_buffer('basis', e)  # 3 x 16

        self.mlp = nn.Linear(self.embedding_dim + 3, dim)

    @staticmethod
    def embed(input, basis):
        projections = torch.einsum(
            'bnd,de->bne', input, basis)
        embeddings = torch.cat([projections.sin(), projections.cos()], dim=2)
        return embeddings

    def forward(self, input):
        # input: B x N x 3
        embed = self.mlp(torch.cat([self.embed(input, self.basis), input], dim=2))  # B x N x C
        return embed


class GraphPosEmbed(nn.Module):
    def __init__(self, cfg, hidden_dim=48, dim=128):
        super().__init__()

        assert hidden_dim % 6 == 0

        self.embedding_dim = hidden_dim
        e = torch.pow(2, torch.arange(self.embedding_dim // 6)).float() * np.pi
        e = torch.stack([
            torch.cat([e, torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6), e,
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6), e]),
        ])
        self.register_buffer('basis', e)  # 3 x 16
        self.num_pos_encoding = cfg.im_configs.dataset.pos_encod_num_features
        self.laplace_encoding = nn.Linear(self.num_pos_encoding, dim)
        self.rw_encoding = nn.Linear(self.num_pos_encoding, dim)
        self.mlp = nn.Linear(self.embedding_dim + 3, dim)

    @staticmethod
    def embed(input, basis):
        projections = torch.einsum(
            'bnd,de->bne', input, basis)
        embeddings = torch.cat([projections.sin(), projections.cos()], dim=2)
        return embeddings

    def forward(self, input):
        # input: B x N x (RW + LAP + 3)
        coords, rw, laplace = input[:, :, :3], input[:, :, 3:3 + self.num_pos_encoding], input[:, :,
                                                                                         3 + self.num_pos_encoding:]
        embed = self.mlp(torch.cat([self.embed(coords, self.basis), coords], dim=2))  # B x N x C
        rw_embed = self.rw_encoding(rw)
        laplace_embed = self.laplace_encoding(laplace)
        embed = embed + rw_embed + laplace_embed
        return embed


# A positinal encoding for tangents and curvature
class TangentCurvaturePosEmbed(nn.Module):
    def __init__(self, cfg, hidden_dim=48, dim=128):
        print("Using Tangent and Curvature Positional Encoding")
        super().__init__()
        assert hidden_dim % 6 == 0

        self.embedding_dim = hidden_dim
        e = torch.pow(2, torch.arange(self.embedding_dim // 6)).float() * np.pi
        e = torch.stack([
            torch.cat([e, torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6), e,
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6), e]),
        ])
        self.register_buffer('basis', e)  # 3 x 16
        self.tangent_and_curvature_encoding = nn.Linear(4, dim)
        # Adding the tangent and curvature encoding
        self.mlp = nn.Linear(self.embedding_dim + 3 + 4, dim)

    @staticmethod
    def embed(input, basis):
        projections = torch.einsum(
            'bnd,de->bne', input, basis)
        embeddings = torch.cat([projections.sin(), projections.cos()], dim=2)
        return embeddings

    def forward(self, input):
        # input: B x N x (RW + LAP + 3)
        coords, tangent_and_curvature = input[:, :, :3], input[:, :, 3:]
        embed = self.mlp(torch.cat([self.embed(coords, self.basis), coords, tangent_and_curvature], dim=2))  # B x N x C
        return embed


class DiagonalGaussianDistribution(object):
    def __init__(self, mean, logvar, deterministic=False):
        self.mean = mean
        self.logvar = logvar
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.deterministic = deterministic
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)
        if self.deterministic:
            self.var = self.std = torch.zeros_like(self.mean).to(device=self.mean.device)

    def sample(self):
        x = self.mean + self.std * torch.randn(self.mean.shape).to(device=self.mean.device)
        return x

    def kl(self, other=None, mask: Optional[torch.Tensor] = None):
        """
        :param other:
        :param mask: Optional BoolTensor of shape [B, M], True for VALID slots.
        :return: 
        """
        if self.deterministic:
            return torch.Tensor([0.])
        else:
            if other is None and mask is None:
                return 0.5 * torch.mean(torch.pow(self.mean, 2)
                                        + self.var - 1.0 - self.logvar,
                                        dim=[1, 2])
            elif mask is not None:
                mask = ~mask  # Inverting since we are following the Transformer convention of False=keep, True=pad
                kl_el = 0.5 * (
                        self.mean.pow(2)
                        + self.var
                        - 1.0
                        - self.logvar
                )  # shape [B, M, D]
                # zero out padded slots
                kl_el = kl_el * mask.unsqueeze(-1)  # True=keep, False=pad
                # sum only over kept entries
                # total KL per example
                kl_sum = kl_el.sum(dim=[1, 2])  # [B]
                # number of kept elements per example = mask.sum(dim=1) * D
                D = self.mean.size(2)
                counts = mask.sum(dim=1).clamp(min=1).float() * D  # [B]
                # average over only valid slots
                return kl_sum / counts
            else:
                return 0.5 * torch.mean(
                    torch.pow(self.mean - other.mean, 2) / other.var
                    + self.var / other.var - 1.0 - self.logvar + other.logvar,
                    dim=[1, 2, 3])

    def nll(self, sample, dims=[1, 2, 3]):
        if self.deterministic:
            return torch.Tensor([0.])
        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(
            logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var,
            dim=dims)

    def mode(self):
        return self.mean


class AutoEncoder(nn.Module):
    def __init__(
            self,
            *,
            depth=24,
            dim=512,
            queries_dim=512,
            output_dim=1,
            num_latents=512,
            heads=8,
            dim_head=64,
            weight_tie_layers=False,
            decoder_ff=False,
            cfg=None
    ):
        super().__init__()

        self.depth = depth

        self.num_latents = num_latents

        self.cross_attend_blocks = nn.ModuleList([
            PreNorm(dim, Attention(dim, dim, heads=1, dim_head=dim, cfg=cfg), context_dim=dim),
            PreNorm(dim, FeedForward(dim))
        ])

        self.cfg = cfg
        self.graph_embed = PointEmbed(dim=dim)

        # Optional self-attention block on the raw point cloud
        self.self_attn_on_raw_pc = None

        # A point embedding layer for the queries
        self.point_embed = PointEmbed(dim=dim)  # No learnable parameters, just a fixed embedding

        get_latent_attn = lambda: PreNorm(dim,
                                          Attention(dim, heads=heads, dim_head=dim_head, drop_path_rate=0.1, cfg=cfg))
        get_latent_ff = lambda: PreNorm(dim, FeedForward(dim, drop_path_rate=0.1))
        get_latent_attn, get_latent_ff = map(cache_fn, (get_latent_attn, get_latent_ff))

        self.layers = nn.ModuleList([])
        cache_args = {'_cache': weight_tie_layers}

        for i in range(depth):
            self.layers.append(nn.ModuleList([
                get_latent_attn(**cache_args),
                get_latent_ff(**cache_args)
            ]))

        self.decoder_cross_attn = PreNorm(queries_dim, Attention(queries_dim, dim, heads=1, dim_head=dim, cfg=cfg),
                                          context_dim=dim)
        self.decoder_ff = PreNorm(queries_dim, FeedForward(queries_dim)) if decoder_ff else None

        self.to_outputs = nn.Linear(queries_dim, output_dim) if exists(output_dim) else nn.Identity()

    def encode(self, graph, mask=None, deterministic_fps: bool = False, extra_data=None) -> Dict[str, torch.Tensor]:
        # pc: B x N x 3
        B, N, D = graph.shape
        pc = graph[:, :, :3]  # Extract the point cloud coordinates, assuming the first 3 columns are x, y, z
        fps_mask = spatial_mask = None
        if mask is None:
            sampled_pc = perform_fps_unmasked(B=B, D=D, N=N, pc=pc, num_latents=self.num_latents)
        else:
            sampled_pc, fps_mask = fps_batch_with_mask(xyz=pc, mask=mask, M=self.num_latents,
                                                       deterministic_fps=deterministic_fps, cfg=self.cfg,
                                                       extra_data=extra_data)

        sampled_pc_embeddings = self.point_embed(sampled_pc)
        graph_embeddings = self.graph_embed(graph)  # Encoding the entire graph

        # Apply optional self-attention and feedforward blocks.
        if exists(self.self_attn_on_raw_pc):
            # Apply self-attention on the raw point cloud embeddings
            self_attn, ff = self.self_attn_on_raw_pc
            graph_embeddings = self_attn(graph_embeddings, mask=mask) + sampled_pc_embeddings
            graph_embeddings = ff(graph_embeddings) + graph_embeddings

        cross_attn, cross_ff = self.cross_attend_blocks

        x = cross_attn(sampled_pc_embeddings, context=graph_embeddings, context_mask=mask,
                       query_mask=fps_mask, spatial_mask=spatial_mask) + sampled_pc_embeddings
        x = cross_ff(x) + x

        x = self.apply_optional_mask(x=x, padding_mask=fps_mask)

        return {
            "x": x,
            "adaptive_latent_mask": fps_mask,
        }

    @staticmethod
    def apply_optional_mask(x, padding_mask):
        # Handling the masked entries after every step
        x = x * (~padding_mask).unsqueeze(-1) if padding_mask is not None else x
        return x

    def decode(self, x, queries, latent_mask=None) -> Dict[str, torch.Tensor]:
        for self_attn, self_ff in self.layers:
            # With the API change, self attention needs the same mask for queries and context
            x = self_attn(x, context_mask=latent_mask, query_mask=latent_mask) + x
            x = self_ff(x) + x
            # Again, masking off the entries explicitly.
            x = self.apply_optional_mask(x=x, padding_mask=latent_mask)

        # cross attend from decoder queries to latents
        queries_embeddings = self.point_embed(queries)
        # We need not explicitly mask in this step. The step is similar to autoreg attn and we should be fine.
        latents = self.decoder_cross_attn(queries_embeddings, context=x, context_mask=latent_mask)

        # optional decoder feedforward
        if exists(self.decoder_ff):
            latents = latents + self.decoder_ff(latents)

        return {"field_out": self.to_outputs(latents)}

    def forward(self, data_dict, device):
        queries = data_dict["sampled_points"].to(device, non_blocking=True)  # (B, N, 3); Since we use pin_memory=True
        point_cloud = data_dict["point_cloud"].to(device, non_blocking=True)  # (B, N, 3); Since we use pin_memory=True
        padding_mask = data_dict["padding_mask"].to(device, non_blocking=True)  # (B, N); Since we use pin_memory=True
        # Now, we can pass the values to the encoder
        encoder_dict = self.encode(point_cloud, mask=padding_mask, extra_data=data_dict)
        x, latent_mask = encoder_dict['x'], encoder_dict['adaptive_latent_mask']
        o = self.decode(x, queries, latent_mask).squeeze(-1)
        return {'x_hat': o}


def save_fps_point_cloud(sampled_pc, filename, save_dir):
    assert filename is not None, "Filename must be provided to save the sampled point cloud."
    assert sampled_pc.shape[
               0] == 1, "Expected sampled_pc to have shape (1, M, 3) where M is the number of sampled points."
    # Save the sampled point cloud to a file
    cloud = pv.PolyData(sampled_pc.squeeze(0).cpu().numpy())
    cloud.save(os.path.join(save_dir, os.path.basename(filename)))


class KLAutoEncoder(nn.Module):
    def __init__(
            self,
            *,
            depth=24,
            dim=512,
            queries_dim=512,
            output_dim=1,
            num_latents=512,
            latent_dim=64,
            heads=8,
            dim_head=64,
            weight_tie_layers=False,
            decoder_ff=False,
            cfg=None
    ):
        super().__init__()

        self.depth = depth

        self.num_latents = num_latents

        self.cross_attend_blocks = nn.ModuleList([
            PreNorm(dim, Attention(dim, dim, heads=1, dim_head=dim, cfg=cfg), context_dim=dim),
            PreNorm(dim, FeedForward(dim))
        ])
        self.cfg = cfg

        # Select between graph and point embedding
        self.graph_embed = PointEmbed(dim=dim)

        self.point_embed = PointEmbed(dim=dim)

        # Optional self-attention block on the raw point cloud
        self.self_attn_on_raw_pc = None

        get_latent_attn = lambda: PreNorm(dim,
                                          Attention(dim, heads=heads, dim_head=dim_head, drop_path_rate=0.1, cfg=cfg))
        get_latent_ff = lambda: PreNorm(dim, FeedForward(dim, drop_path_rate=0.1))
        get_latent_attn, get_latent_ff = map(cache_fn, (get_latent_attn, get_latent_ff))

        self.layers = nn.ModuleList([])
        cache_args = {'_cache': weight_tie_layers}

        for i in range(depth):
            self.layers.append(nn.ModuleList([
                get_latent_attn(**cache_args),
                get_latent_ff(**cache_args)
            ]))

        self.decoder_cross_attn = PreNorm(queries_dim, Attention(queries_dim, dim, heads=1, dim_head=dim, cfg=cfg),
                                          context_dim=dim)
        self.decoder_ff = PreNorm(queries_dim, FeedForward(queries_dim)) if decoder_ff else None

        self.to_outputs = nn.Linear(queries_dim, output_dim) if exists(output_dim) else nn.Identity()

        self.proj = nn.Linear(latent_dim, dim)

        self.mean_fc = nn.Linear(dim, latent_dim)
        self.logvar_fc = nn.Linear(dim, latent_dim)

    def encode(self, graph, mask=None, deterministic_fps: bool = False,
               save_fps: bool = False, filename: str = None, save_dir: str = None,
               extra_data=None):
        """
        Encode the point cloud into latent space using FPS sampling and cross-attention.
        :param graph: The original graph tensor of shape (B, N, 3 + Optional[RW, LAP]).
        :param mask: Padding mask tensor of shape (B, N), where True indicates padding.
        :param save_fps: Save the sampled point cloud after FPS sampling for debugging purposes.
        :param filename: target filename. Would append '_fps.vtp' to the filename.
        :param save_dir: target directory to save the sampled point cloud.
        :param deterministic_fps: Make the FPS sampling deterministic.
        :return:
        """
        # pc: B x N x 3
        B, N, D = graph.shape
        pc = graph[:, :, :3]  # Extract the point cloud coordinates, assuming the first 3 columns are x, y, z

        sampled_pc_mask = spatial_mask = None
        if mask is None:
            sampled_pc = perform_fps_unmasked(B=B, D=D, N=N, pc=pc,
                                              num_latents=self.num_latents)
        else:
            sampled_pc, sampled_pc_mask = fps_batch_with_mask(xyz=pc, mask=mask, M=self.num_latents,
                                                              deterministic_fps=deterministic_fps, cfg=self.cfg,
                                                              extra_data=extra_data)
        if save_fps:
            # Should be invoked for debugging purposes during inference
            save_fps_point_cloud(sampled_pc, filename, save_dir)

        sampled_pc_embeddings = self.point_embed(sampled_pc)
        graph_embeddings = self.graph_embed(graph)  # Encoding the entire graph

        # Apply optional self-attention and feedforward blocks.
        if exists(self.self_attn_on_raw_pc):
            # Apply self-attention on the raw point cloud embeddings
            self_attn, ff = self.self_attn_on_raw_pc
            graph_embeddings = self_attn(graph_embeddings, mask=mask) + graph_embeddings
            graph_embeddings = ff(graph_embeddings) + graph_embeddings

        cross_attn, cross_ff = self.cross_attend_blocks

        x = cross_attn(sampled_pc_embeddings, context=graph_embeddings, context_mask=mask,
                       query_mask=sampled_pc_mask, spatial_mask=spatial_mask) + sampled_pc_embeddings
        x = cross_ff(x) + x

        # Handling the masked entries after every step
        x = self.apply_optional_mask(x=x, padding_mask=sampled_pc_mask)

        mean = self.mean_fc(x)
        logvar = self.logvar_fc(x)

        posterior = DiagonalGaussianDistribution(mean, logvar)
        x = posterior.sample()
        kl = posterior.kl(
            mask=sampled_pc_mask)  # Padding convention is inverse of the transformer convention, i.e., True=keep, False=pad

        # Handling the masked entries after every step
        x = self.apply_optional_mask(x=x, padding_mask=sampled_pc_mask)

        return {
            "kl": kl,
            "x": x,
            "mean": mean,  # Done for computing stochasticity of the KL term
            "adaptive_latent_mask": sampled_pc_mask,
        }

    @staticmethod
    def apply_optional_mask(x, padding_mask):
        # Handling the masked entries after every step
        x = x * (~padding_mask).unsqueeze(-1) if padding_mask is not None else x
        return x

    def decode(self, x, queries, mask=None) -> Dict[str, torch.Tensor]:
        x = self.proj(x)
        # Again, masking off the entries explicitly.
        x = self.apply_optional_mask(x, padding_mask=mask)
        for self_attn, self_ff in self.layers:
            x = self_attn(x, context_mask=mask,
                          query_mask=mask) + x  # With the API change, self attention needs both vars
            x = self_ff(x) + x
            # Again, masking off the entries explicitly.
            x = self.apply_optional_mask(x=x, padding_mask=mask)

        # cross attend from decoder queries to latents
        queries_embeddings = self.point_embed(queries)
        # We need not explicitly mask in this step. The step is similar to autoreg attn and we should be fine.
        latents = self.decoder_cross_attn(queries_embeddings, context=x, context_mask=mask)

        # optional decoder feedforward
        if exists(self.decoder_ff):
            latents = latents + self.decoder_ff(latents)
        return {"field_out": self.to_outputs(latents)}

    def forward(self, data_dict, device):
        # Adding some extra parameters to the forward function
        queries = data_dict["sampled_points"].to(device, non_blocking=True)  # (B, N, 3); Since we use pin_memory=True
        point_cloud = data_dict["point_cloud"].to(device, non_blocking=True)  # (B, N, 3); Since we use pin_memory=True
        padding_mask = data_dict["padding_mask"].to(device, non_blocking=True)  # (B, N); Since we use pin_memory=True
        # Now, we can pass the values to the encoder
        encoder_dict = self.encode(point_cloud, mask=padding_mask, extra_data=data_dict)
        kl, x, latent_mask = encoder_dict['kl'], encoder_dict['x'], encoder_dict['adaptive_latent_mask']
        o = self.decode(x, queries, latent_mask)["field_out"].squeeze(-1)
        return {'x_hat': o, 'kl': kl}


def create_autoencoder(cfg, dim=512, M=512, latent_dim=64, determinisitc=False):
    output_dim = 1
    if determinisitc:
        model = AutoEncoder(
            depth=24,
            dim=dim,
            queries_dim=dim,
            output_dim=output_dim,
            num_latents=M,
            heads=8,
            dim_head=64,
            cfg=cfg
        )
    else:
        model = KLAutoEncoder(
            depth=24,
            dim=dim,
            queries_dim=dim,
            output_dim=output_dim,
            num_latents=M,
            latent_dim=latent_dim,
            heads=8,
            dim_head=64,
            cfg=cfg
        )
    return model


def kl_d512_m512_l512(cfg):
    return create_autoencoder(cfg, dim=512, M=512, latent_dim=512,   
                              determinisitc=False)


def kl_d512_m512_l64(cfg):
    return create_autoencoder(cfg, dim=512, M=512, latent_dim=64,   
                              determinisitc=False)


def kl_d512_m512_l32(cfg):
    return create_autoencoder(cfg, dim=512, M=512, latent_dim=32,   
                              determinisitc=False)


def kl_d256_m512_l32(cfg):
    return create_autoencoder(cfg, dim=256, M=512, latent_dim=32,   
                              determinisitc=False)


def kl_d256_m768_l32(cfg):
    return create_autoencoder(cfg, dim=256, M=768, latent_dim=32,   
                              determinisitc=False)


def kl_d1024_m512_l32(cfg):
    return create_autoencoder(cfg, dim=1024, M=512, latent_dim=32,   
                              determinisitc=False)


# New models with smaller latent dimensions
def kl_d512_m512_l16(cfg):
    return create_autoencoder(cfg, dim=512, M=512, latent_dim=16,   
                              determinisitc=False)


def kl_d256_m512_l16(cfg):
    return create_autoencoder(cfg, dim=256, M=512, latent_dim=16,   
                              determinisitc=False)


def kl_d512_m512_l8(cfg):
    return create_autoencoder(cfg, dim=512, M=512, latent_dim=8,   
                              determinisitc=False)


def kl_d256_m512_l8(cfg):
    return create_autoencoder(cfg, dim=256, M=512, latent_dim=8,   
                              determinisitc=False)


def kl_d512_m512_l4(cfg):
    return create_autoencoder(cfg, dim=512, M=512, latent_dim=4,   
                              determinisitc=False)


def kl_d256_m512_l4(cfg):
    return create_autoencoder(cfg, dim=256, M=512, latent_dim=4,   
                              determinisitc=False)


def kl_d512_m512_l2(cfg):
    return create_autoencoder(cfg, dim=512, M=512, latent_dim=2,   
                              determinisitc=False)


def kl_d512_m512_l1(cfg):
    return create_autoencoder(cfg, dim=512, M=512, latent_dim=1,   
                              determinisitc=False)


def kl_d256_m512_l1(cfg):
    return create_autoencoder(cfg, dim=256, M=512, latent_dim=1,   
                              determinisitc=False)


###
def ae_d512_m512(cfg):
    return create_autoencoder(cfg, dim=512, M=512,    determinisitc=True)


def ae_d1024_m64(cfg):
    return create_autoencoder(cfg, dim=1024, M=64,    determinisitc=True)


def ae_d64_m1024(cfg):
    return create_autoencoder(cfg, dim=64, M=1024,    determinisitc=True)


def ae_d256_m256(cfg):
    return create_autoencoder(cfg, dim=256, M=256,    determinisitc=True)


def ae_d512_m256(cfg):
    return create_autoencoder(cfg, dim=512, M=256,    determinisitc=True)


def ae_d512_m128(cfg):
    return create_autoencoder(cfg, dim=512, M=128,    determinisitc=True)


def ae_d512_m64(cfg):
    return create_autoencoder(cfg, dim=512, M=64,    determinisitc=True)


###
def ae_d256_m512(cfg):
    return create_autoencoder(cfg, dim=256, M=512,    determinisitc=True)


def ae_d128_m512(cfg):
    return create_autoencoder(cfg, dim=128, M=512,    determinisitc=True)


def ae_d64_m512(cfg):
    return create_autoencoder(cfg, dim=64, M=512,    determinisitc=True)


if __name__ == '__main__':
    from environment_setup import load_config

    cfg = load_config()
    num_points = 1024
    # cfg.im_configs.dataset.max_num_graph_nodes = 32
    model = kl_d512_m512_l32(cfg=cfg)
    batch_size = 4

    point_cloud = torch.rand((batch_size, num_points, 3)) * 2 - 1  # normalized between -1 and 1
    # Create query points (e.g., sampled using your grid or surface-weighted strategy)
    num_query = 2048
    query_points = torch.rand((batch_size, num_query, 3)) * 2 - 1
    sample_mask = torch.zeros((batch_size, num_points), dtype=torch.bool)  # B, N
    sample_mask[:, num_points // 2:] = True  # Example: mask half of the points

    # Sampled keypoints
    sampled_pc_data = torch.randn((batch_size, 256, 3))
    sampled_pc_mask = torch.zeros((batch_size, 256), dtype=torch.bool)
    sampled_pc_mask[:, 128:] = True  # Mask half the sampled points
    # With bifurcation masks, it is not trivial to compute things based on random points.
    data_dict = {
        "sampled_points": query_points,  # (B, N, 3); Since we use pin_memory=True
        "point_cloud": point_cloud,
        "padding_mask": sample_mask,
        "rw_pos_encoding": torch.zeros((batch_size, num_points, cfg.im_configs.dataset.pos_encod_num_features)),
        "lap_pos_encoding": torch.zeros((batch_size, num_points, cfg.im_configs.dataset.pos_encod_num_features)),
        "sampled_pc_mask": sampled_pc_mask,
        "sampled_pc": sampled_pc_data
    }

    out = model(data_dict=data_dict, device="cpu")  # Use 'cuda' if you have a GPU
    print(out['x_hat'].shape)
    print(out['x_hat'])
