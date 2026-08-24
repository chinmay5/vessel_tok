import glob
import os
from typing import Optional, Tuple, List, Dict

import nibabel
import numpy as np
import torch
from pytorch3d.ops import sample_farthest_points as fps3d
from pytorch3d.loss import chamfer_distance
from skimage.morphology import skeletonize
from tqdm import tqdm
import pyvista as pv
from scipy.spatial.distance import cdist

from diffusion_on_implicit_fn.run_diffusion_training import setup_stage_one_im_model
from environment_setup import load_config, category_id_to_name
from implicit_fn_attempt.im_dataset.dataset_factory import create_dataloaders
from implicit_fn_attempt.im_metrics.train_point_net import PointNetClsModel
from implicit_fn_attempt.im_training.train_utils import set_reproducible_seed


def get_gt_mesh_folder(cfg, train_dataset):
    from implicit_fn_attempt.im_metrics.compute_recons_metric import ReconstructionMetricMediator
    rm = ReconstructionMetricMediator(cfg=cfg, dataset=train_dataset)
    all_train_files = getattr(train_dataset, "data", None)
    if all_train_files is None:
        all_train_files = getattr(train_dataset, "files", None)
    if all_train_files is None:
        raise AttributeError("train_dataset must have either a 'data' or 'files' attribute.")

    missing_files = []
    for abs_filename in tqdm(all_train_files):
        filename = os.path.basename(abs_filename)
        if not os.path.exists(os.path.join(rm.df_path, filename)):
            missing_files.append(filename)
    if len(missing_files) > 0:
        print(f"Found {len(missing_files)} missing GT meshes. Building the GT field now...")
        print(missing_files)
        rm._build_ground_truth_field()
    return rm.df_path


class PointNetFIDComputationMediator:
    """
    GPU-only metrics for skeleton point clouds:
      • FID (via PointNet features)               [unchanged]
      • Energy distance with Chamfer ("MMD-CD")   [your previous summary, nonnegative]
      • Achlioptas-style metrics with CD: MMD-CD (nearest-neighbor) and COV-CD
      • Earth Mover's Distance (EMD) metrics: MMD-EMD and COV-EMD
    """

    def __init__(
            self,
            pointnet_model: torch.nn.Module,
            target_n: int,
            device: Optional[torch.device] = None,
    ):
        self.device = device if device is not None else torch.device("cuda:0")
        assert self.device.type == "cuda", "This implementation requires CUDA GPU"

        self.model = pointnet_model.to(self.device)
        self.model.eval()
        self.target_n = target_n

    @torch.inference_mode()
    def compute_all_metrics(
            self,
            folder_a: str,
            folder_b: str,
            random_seed: Optional[int] = 42,
            batch_size: int = 128,
    ) -> Dict[str, float]:
        """
        folder_a : assumed REAL (B)
        folder_b : assumed GENERATED (A)
        """
        if random_seed is not None:
            self._seed_everything(random_seed)

        # Load / build skeletons
        skeleton_dict_real, skeleton_dict_gen = self._load_skeletons(folder_a, folder_b)

        # Reduce the number of samples for computational feasibility
        num_samples = 50
        # Normalize + sample to GPU tensors
        pc_list_real = self._prepare_point_clouds(skeleton_dict_real, num_samples=num_samples)  # B
        pc_list_gen = self._prepare_point_clouds(skeleton_dict_gen, num_samples=num_samples)  # A

        metrics: Dict[str, float] = {}

        # 1) FID on PointNet features (unchanged)
        print("Computing FID on PointNet features...")
        metrics['fid'] = self._compute_fid_from_skeletons(skeleton_dict_real, skeleton_dict_gen)

        # 2) Pairwise Chamfer matrices
        print("Precomputing pairwise Chamfer distance matrices on GPU...")
        D_rr_cd, D_gg_cd, D_rg_cd = self._compute_pairwise_chamfer_matrices(
            pc_list_real, pc_list_gen, batch_size=batch_size
        )
        D_ag_cd = self._batched_chamfer_pairwise(pc_list_gen, pc_list_real, batch_size)  # A×B

        # Sanity
        for name, D in (("D_rr", D_rr_cd), ("D_gg", D_gg_cd), ("D_rg", D_rg_cd), ("D_ag", D_ag_cd)):
            if np.any(D < -1e-9):
                raise ValueError(f"{name} contains negative distances below tolerance.")

        # 3) Energy distance ("MMD-CD" summary)
        print("Computing energy distance (Chamfer) and statistics...")
        metrics['mmd_cd_mean'] = self._mmd_from_mats(D_rr_cd, D_gg_cd, D_rg_cd)
        metrics['mmd_cd_std'] = self._compute_mmd_std(D_rr_cd, D_gg_cd, D_rg_cd)

        # 4) CD stats
        metrics['cd_aa_mean'], metrics['cd_aa_std'] = self._symmetric_matrix_stats(D_rr_cd)
        metrics['cd_bb_mean'], metrics['cd_bb_std'] = self._symmetric_matrix_stats(D_gg_cd)
        metrics['cd_ab_mean'], metrics['cd_ab_std'] = self._rectangular_matrix_stats(D_rg_cd)

        # 5) Achlioptas-style MMD-CD and COV-CD
        print("Computing Achlioptas MMD-CD and COV-CD (generated → real NN)...")
        mmd_cd_ach, cov_cd = self._achlioptas_mmd_cov_from_cross(D_ag_cd)
        metrics['mmd_cd_ach'] = float(mmd_cd_ach)
        metrics['cov_cd'] = float(cov_cd)

        # 6) Pairwise EMD matrices (CPU-based optimal transport)
        print("Precomputing pairwise EMD matrices (optimal transport)...")
        D_rr_emd, D_gg_emd, D_rg_emd = self._compute_pairwise_emd_matrices(
            pc_list_real, pc_list_gen
        )
        pc_list_gen_np = [pc.cpu().numpy() for pc in pc_list_gen]
        pc_list_real_np = [pc.cpu().numpy() for pc in pc_list_real]
        D_ag_emd = self._batched_emd_pairwise(pc_list_gen_np, pc_list_real_np)  # A×B

        # Sanity
        for name, D in (("D_rr_emd", D_rr_emd), ("D_gg_emd", D_gg_emd), ("D_rg_emd", D_rg_emd), ("D_ag_emd", D_ag_emd)):
            if np.any(D < -1e-9):
                raise ValueError(f"{name} contains negative distances below tolerance.")

        # 7) Energy distance ("MMD-EMD" summary)
        print("Computing energy distance (EMD) and statistics...")
        metrics['mmd_emd_mean'] = self._mmd_from_mats(D_rr_emd, D_gg_emd, D_rg_emd)
        metrics['mmd_emd_std'] = self._compute_mmd_std(D_rr_emd, D_gg_emd, D_rg_emd)

        # 8) EMD stats
        metrics['emd_aa_mean'], metrics['emd_aa_std'] = self._symmetric_matrix_stats(D_rr_emd)
        metrics['emd_bb_mean'], metrics['emd_bb_std'] = self._symmetric_matrix_stats(D_gg_emd)
        metrics['emd_ab_mean'], metrics['emd_ab_std'] = self._rectangular_matrix_stats(D_rg_emd)

        # 9) Achlioptas-style MMD-EMD and COV-EMD
        print("Computing Achlioptas MMD-EMD and COV-EMD (generated → real NN)...")
        mmd_emd_ach, cov_emd = self._achlioptas_mmd_cov_from_cross(D_ag_emd)
        metrics['mmd_emd_ach'] = float(mmd_emd_ach)
        metrics['cov_emd'] = float(cov_emd)

        return metrics

    # ---------- EMD computation helpers ----------
    # 1) Use POT library (faster optimal transport solver)
    # Install: pip install pot

    from ot import emd_1d
    # import ot as pot

    @staticmethod
    def _compute_emd_single_fast(pc1: np.ndarray, pc2: np.ndarray, sample_size: int = 1000) -> float:
        """
        Fast EMD using POT with random downsampling.
        Samples up to sample_size points from each cloud before computing.
        """
        if pc1.shape[0] == 0 or pc2.shape[0] == 0:
            return 0.0

        # Random downsample if needed
        rng = np.random.default_rng()
        if pc1.shape[0] > sample_size:
            idx1 = rng.choice(pc1.shape[0], size=sample_size, replace=False)
            pc1 = pc1[idx1]
        if pc2.shape[0] > sample_size:
            idx2 = rng.choice(pc2.shape[0], size=sample_size, replace=False)
            pc2 = pc2[idx2]

        # Uniform weights
        a = np.ones(pc1.shape[0]) / pc1.shape[0]
        b = np.ones(pc2.shape[0]) / pc2.shape[0]

        # Pairwise L2 cost
        M = cdist(pc1, pc2, metric='euclidean')

        # Solve OT with POT
        import ot
        emd = float(ot.emd2(a, b, M))
        return emd
    def _compute_pairwise_emd_matrices(
            self,
            pc_list_real: List[torch.Tensor],
            pc_list_gen: List[torch.Tensor],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns:
          D_rr_emd: real-real (symmetric)
          D_gg_emd: gen-gen  (symmetric)
          D_rg_emd: real-gen (rectangular)
        """
        pc_list_real_np = [pc.cpu().numpy() for pc in pc_list_real]
        pc_list_gen_np = [pc.cpu().numpy() for pc in pc_list_gen]

        D_rg_emd = self._batched_emd_pairwise(pc_list_real_np, pc_list_gen_np)
        D_rr_emd = self._batched_emd_pairwise(pc_list_real_np, pc_list_real_np)
        D_gg_emd = self._batched_emd_pairwise(pc_list_gen_np, pc_list_gen_np)

        return D_rr_emd, D_gg_emd, D_rg_emd

    @staticmethod
    def _batched_emd_pairwise(
            pc_list_x: List[np.ndarray],
            pc_list_y: List[np.ndarray],
    ) -> np.ndarray:
        """
        Compute pairwise EMD between all pairs of point clouds.
        pc_list_x, pc_list_y: lists of [N, 3] numpy arrays
        Returns: [len(pc_list_x), len(pc_list_y)] distance matrix
        """
        n_x = len(pc_list_x)
        n_y = len(pc_list_y)
        D = np.zeros((n_x, n_y), dtype=np.float64)

        for i in tqdm(range(n_x), desc="EMD pairwise (outer)"):
            for j in range(n_y):
                D[i, j] = PointNetFIDComputationMediator._compute_emd_single_fast(
                    pc_list_x[i], pc_list_y[j]
                )

        return D

    # ---------- Achlioptas helpers (CD-based and EMD-based) ----------
    @staticmethod
    def _achlioptas_mmd_cov_from_cross(D_ab: np.ndarray) -> Tuple[float, float]:
        """
        D_ab shape [|A|,|B|] with A=generated rows, B=real cols.
          • MMD = mean_{a∈A} min_{b∈B} D_ab[a,b]
          • COV = |{ argmin_b D_ab[a,b] : a∈A }| / |B|
        """
        if D_ab.size == 0:
            return 0.0, 0.0
        nn_b_for_a = D_ab.argmin(axis=1)  # [|A|]
        mins = D_ab[np.arange(D_ab.shape[0]), nn_b_for_a]  # [|A|]
        mmd = float(mins.mean())
        cov = float(len(np.unique(nn_b_for_a)) / D_ab.shape[1])
        return mmd, cov

    # ---------- Stats helpers ----------
    @staticmethod
    def _symmetric_matrix_stats(D: np.ndarray) -> Tuple[float, float]:
        n = D.shape[0]
        if n <= 1:
            return 0.0, 0.0
        iu = np.triu_indices(n, 1)
        vals = D[iu]
        if vals.size == 0:
            return 0.0, 0.0
        return float(vals.mean()), float(vals.std())

    @staticmethod
    def _rectangular_matrix_stats(D: np.ndarray) -> Tuple[float, float]:
        if D.size == 0:
            return 0.0, 0.0
        return float(D.mean()), float(D.std())

    # ---------- Preparation ----------
    def _prepare_point_clouds(self, skeleton_dict: Dict[str, np.ndarray], num_samples: int) -> List[torch.Tensor]:
        pcs = []
        for pc_np in skeleton_dict.values():
            pc_norm = self.normalize_point_cloud(pc_np)
            pc_tensor = torch.from_numpy(pc_norm).float().to(self.device)
            pcs.append(self.preprocess_skeleton_pc(pc_tensor))
        if len(pcs) > num_samples:
            pcs = pcs[:num_samples]
        return pcs

    # ---------- Pairwise Chamfer ----------
    def _compute_pairwise_chamfer_matrices(
            self,
            pc_list_real: List[torch.Tensor],
            pc_list_gen: List[torch.Tensor],
            batch_size: int = 128,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns:
          D_rr: real-real (symmetric)
          D_gg: gen-gen  (symmetric)
          D_rg: real-gen (rectangular)
        """
        D_rg = self._batched_chamfer_pairwise(pc_list_real, pc_list_gen, batch_size)
        D_rr = self._batched_chamfer_pairwise(pc_list_real, pc_list_real, batch_size)
        D_gg = self._batched_chamfer_pairwise(pc_list_gen, pc_list_gen, batch_size)
        return D_rr, D_gg, D_rg

    def _batched_chamfer_pairwise(
            self,
            pc_list_x: List[torch.Tensor],
            pc_list_y: List[torch.Tensor],
            batch_size: int = 128,
    ) -> np.ndarray:
        n_x = len(pc_list_x)
        n_y = len(pc_list_y)
        D = np.zeros((n_x, n_y), dtype=np.float64)

        all_pairs = [(i, j) for i in range(n_x) for j in range(n_y)]

        for batch_start in tqdm(
                range(0, len(all_pairs), batch_size),
                desc="Batched Chamfer pairwise"
        ):
            batch_pairs = all_pairs[batch_start:batch_start + batch_size]

            x_batch = torch.stack([pc_list_x[i] for i, _ in batch_pairs])  # [B, N, 3]
            y_batch = torch.stack([pc_list_y[j] for _, j in batch_pairs])  # [B, N, 3]

            cd_batch, _ = chamfer_distance(x_batch, y_batch, batch_reduction=None)  # [B]
            cd_batch = cd_batch.detach().cpu().numpy().astype(np.float64, copy=False)

            for idx, (i, j) in enumerate(batch_pairs):
                D[i, j] = float(cd_batch[idx])

        return D

    # ---------- I/O / skeletonization ----------
    def _load_skeletons(
            self, folder_a: str, folder_b: str
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Load or generate skeleton point clouds from both folders.
        We assume folder_a = REAL, folder_b = GENERATED.
        Accepts either precomputed *skeleton.vtp or raw .nii.gz volumes.
        """
        files_real = sorted(glob.glob(os.path.join(folder_a, "*nii.gz")))
        files_real_skel = sorted(glob.glob(os.path.join(folder_a, "*skeleton.vtp")))
        files_gen = sorted(glob.glob(os.path.join(folder_b, "*nii.gz")))
        # files_gen_skel = sorted(glob.glob(os.path.join(folder_b, "*skeleton.vtp")))
        files_gen_skel = sorted(glob.glob(os.path.join(folder_b, "*.vtp")))

        if len(files_real) == 0:
            assert len(files_real_skel) > 0, f"No files found in: {folder_a}"
        if len(files_gen) == 0:
            assert len(files_gen_skel) > 0, f"No files found in: {folder_b}"

        # Real
        if len(files_real_skel) == 0:
            skeleton_dict_real = self.skeletonize_occupancy_field(files_real)
        else:
            skeleton_dict_real = self._load_vtp_files(files_real_skel)

        # Generated
        if len(files_gen_skel) == 0:
            skeleton_dict_gen = self.skeletonize_occupancy_field(files_gen)
        else:
            skeleton_dict_gen = self._load_vtp_files(files_gen_skel)

        return skeleton_dict_real, skeleton_dict_gen

    @staticmethod
    def _load_vtp_files(vtp_files: List[str]) -> Dict[str, np.ndarray]:
        skeleton_dict = {}
        for skeleton_file in vtp_files:
            skeleton_pc = np.asarray(pv.read(skeleton_file).points, dtype=np.float32)
            skeleton_dict[os.path.basename(skeleton_file)] = skeleton_pc
        return skeleton_dict

    @staticmethod
    def skeletonize_occupancy_field(files: List[str]) -> Dict[str, np.ndarray]:
        print("Skeletonizing occupancy fields...")
        skeleton_files = {}
        for occ_field_name in tqdm(files):
            occ_field = nibabel.load(occ_field_name).get_fdata()
            occ_field = (occ_field > 0.5).astype(np.uint8)
            skeleton_pc = skeletonize(occ_field)
            skeleton_points = np.array(np.nonzero(skeleton_pc)).T  # (N,3) voxel coords
            skeleton_files[os.path.basename(occ_field_name)] = skeleton_points.astype(np.float32)

            # Save skeleton VTP for future use
            pv.PolyData(skeleton_points.astype(np.float32)).save(
                occ_field_name.replace(".nii.gz", "_skeleton.vtp")
            )

        return skeleton_files

    # ---------- FPS / normalization ----------
    def preprocess_skeleton_pc(self, pc: torch.Tensor) -> torch.Tensor:
        """
        Sample or upsample point cloud to target_n points.
        pc: [P,3] on GPU -> returns [target_n,3]
        """
        P = pc.shape[0]
        if P >= self.target_n:
            pc_batch = pc[:, :3].unsqueeze(0)  # [1, P, 3]
            _, idx = fps3d(pc_batch, K=self.target_n)
            return pc[idx[0]]
        else:
            idx = torch.randint(0, P, (self.target_n - P,), device=self.device)
            return torch.cat([pc, pc[idx]], dim=0)

    @staticmethod
    def normalize_point_cloud(points: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        """
        Centers to bbox center and scales to unit box (max half-extent → 1).
        """
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must be (N,3), got {points.shape}")
        mins = points.min(axis=0)
        maxs = points.max(axis=0)
        center = (maxs + mins) / 2.0
        half_extents = (maxs - mins) / 2.0
        scale = float(np.max(half_extents))
        if scale < eps:
            scale = 1.0
        return ((points - center) / scale).astype(np.float32, copy=False)

    # ---------- FID helpers (unchanged) ----------
    def _compute_fid_from_skeletons(
            self,
            skeleton_dict_a: Dict[str, np.ndarray],
            skeleton_dict_b: Dict[str, np.ndarray],
    ) -> float:
        feats_a = self._extract_features(skeleton_dict_a)
        feats_b = self._extract_features(skeleton_dict_b)
        mu_a, cov_a = self._mean_and_cov(feats_a)
        mu_b, cov_b = self._mean_and_cov(feats_b)
        fid_value = self._frechet_distance(mu_a, cov_a, mu_b, cov_b)
        return float(fid_value)

    def _extract_features(self, skeleton_dict: Dict[str, np.ndarray]) -> np.ndarray:
        feats = []
        for skeleton_pc in tqdm(skeleton_dict.values(), desc="Extracting features"):
            pc_norm = self.normalize_point_cloud(skeleton_pc)
            pc_tensor = torch.from_numpy(pc_norm).float().to(self.device)
            if pc_tensor.shape[0] < 512:
                # At least 512 points needed for PointNet
                continue
            pc_tensor = pc_tensor.unsqueeze(0).permute(0, 2, 1)  # [1, 3, N]
            feat = self.model.forward(pc_tensor, is_feature_extractor=True).squeeze(0)
            feats.append(self._to_numpy_1d(feat))
        return np.stack(feats, axis=0)

    # ---------- Energy distance ("MMD-CD" and "MMD-EMD" summary) ----------
    @staticmethod
    def _mmd_from_mats(D_aa: np.ndarray, D_bb: np.ndarray, D_ab: np.ndarray) -> float:
        """
        Energy distance (nonnegative):
        2*E[d(X,Y)] - E[d(X,X')] - E[d(Y,Y')]
        Works for both Chamfer and EMD distances.
        """

        def upper_mean(M: np.ndarray) -> float:
            n = M.shape[0]
            if n <= 1:
                return 0.0
            iu = np.triu_indices(n, 1)
            return float(M[iu].mean()) if iu[0].size > 0 else 0.0

        intra_a = upper_mean(D_aa)
        intra_b = upper_mean(D_bb)
        inter = float(D_ab.mean()) if D_ab.size > 0 else 0.0
        val = 2.0 * inter - intra_a - intra_b
        return float(max(val, 0.0))

    @staticmethod
    def _compute_mmd_std(
            D_aa: np.ndarray,
            D_bb: np.ndarray,
            D_ab: np.ndarray,
            n_bootstrap: int = 100,
    ) -> float:
        n_a, n_b = D_ab.shape
        mmd_samples = []

        rng = np.random.default_rng()

        def upper_mean(M: np.ndarray) -> float:
            n = M.shape[0]
            if n <= 1:
                return 0.0
            iu = np.triu_indices(n, 1)
            return float(M[iu].mean()) if iu[0].size > 0 else 0.0

        for _ in range(n_bootstrap):
            idx_a = rng.integers(low=0, high=n_a, size=n_a, endpoint=False)
            idx_b = rng.integers(low=0, high=n_b, size=n_b, endpoint=False)
            D_aa_boot = D_aa[np.ix_(idx_a, idx_a)]
            D_bb_boot = D_bb[np.ix_(idx_b, idx_b)]
            D_ab_boot = D_ab[np.ix_(idx_a, idx_b)]
            mmd = 2.0 * D_ab_boot.mean() - upper_mean(D_aa_boot) - upper_mean(D_bb_boot)
            mmd_samples.append(mmd)

        return float(np.std(mmd_samples, ddof=1) if len(mmd_samples) > 1 else 0.0)

    # ---------- FID math helpers ----------
    @staticmethod
    def _to_numpy_1d(x: torch.Tensor) -> np.ndarray:
        if x is None:
            raise ValueError("feature_extractor returned None")
        x = x.detach().cpu().numpy()
        if x.ndim != 1:
            raise ValueError(f"Expected 1D feature vector, got shape {x.shape}")
        return x.astype(np.float64, copy=False)

    @staticmethod
    def _mean_and_cov(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if features.ndim != 2:
            raise ValueError(f"features must be (N, D); got shape {features.shape}")
        feats64 = features.astype(np.float64, copy=False)
        mu = np.mean(feats64, axis=0)
        cov = np.cov(feats64, rowvar=False)
        return mu, cov

    @staticmethod
    def _frechet_distance(
            mu1: np.ndarray,
            cov1: np.ndarray,
            mu2: np.ndarray,
            cov2: np.ndarray,
            eps: float = 1e-6,
    ) -> float:
        mu1 = np.atleast_1d(mu1.astype(np.float64))
        mu2 = np.atleast_1d(mu2.astype(np.float64))
        cov1 = np.atleast_2d(cov1.astype(np.float64))
        cov2 = np.atleast_2d(cov2.astype(np.float64))

        if mu1.shape != mu2.shape:
            raise ValueError("Mean vectors have different shapes.")
        if cov1.shape != cov2.shape:
            raise ValueError("Covariance matrices have different shapes.")

        mean_diff = mu1 - mu2
        mean_norm_sq = float(mean_diff.dot(mean_diff))

        d = cov1.shape[0]
        eye = np.eye(d, dtype=np.float64)
        cov1_s = cov1 + eps * eye
        cov2_s = cov2 + eps * eye

        evals1, evecs1 = np.linalg.eigh(cov1_s)
        evals1 = np.clip(evals1, 0.0, None)
        sqrt_cov1 = (evecs1 * np.sqrt(evals1)[None, :]) @ evecs1.T

        M = sqrt_cov1 @ cov2_s @ sqrt_cov1
        M = 0.5 * (M + M.T)

        evalsM, _ = np.linalg.eigh(M)
        evalsM = np.clip(evalsM, 0.0, None)
        trace_sqrtM = float(np.sum(np.sqrt(evalsM)))

        fid = mean_norm_sq + float(np.trace(cov1_s) + np.trace(cov2_s) - 2.0 * trace_sqrtM)
        return max(fid, 0.0)

    @staticmethod
    def _seed_everything(seed: int) -> None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    set_reproducible_seed(42)
    cfg = load_config()
    cfg.im_configs.dataset.dataset_type = "atm" #"combined"
    cfg.im_configs.training.model_name = "vessel_tok"
    cfg.im_configs.training.is_baseline = True
    cfg.im_configs.training.num_points_per_axis_sampling = 512
    device = torch.device("cuda")

    num_classes = len(category_id_to_name.keys())
    model = PointNetClsModel(num_class=num_classes, normal_channel=False)
    model.load_state_dict(
        torch.load(os.path.join(cfg.setup.GRAPH_POS_CACHE_DIR, "best_point_net_model.pth"))
    )

    # Initialize mediator (GPU-only, target_n=2048 as used in training)
    mediator = PointNetFIDComputationMediator(
        pointnet_model=model, device=device, target_n=2048
    )

    # Get folders
    from diffusion_on_implicit_fn.diffusion_utils import get_generated_point_cloud_dir

    _, _, im_pc_dir = setup_stage_one_im_model(cfg=cfg, device=device)
    # pc_dir = get_generated_point_cloud_dir(cfg=cfg, im_pc_dir=im_pc_dir)
    train_loader, _, _, _ = create_dataloaders(batch_size=1, cfg=cfg, is_eval=True)
    gt_mesh_folder = get_gt_mesh_folder(cfg=cfg, train_dataset=train_loader.dataset)
    # generated_mesh_folder = os.path.join(pc_dir, "epoch_inference")
    generated_mesh_folder = "/mnt/dog/common_model_checkpoints/diffusion_baseline/sampled_pointclouds"

    print(f"\nGT (REAL) folder: {gt_mesh_folder}")
    print(f"Generated folder: {generated_mesh_folder}")

    print("\n" + "=" * 60)
    print("Computing FID, Energy-CD, Energy-EMD, and Achlioptas metrics [GPU/CPU]...")
    print("=" * 60 + "\n")

    metrics = mediator.compute_all_metrics(
        folder_a=gt_mesh_folder,  # REAL (B)
        folder_b=generated_mesh_folder,  # GENERATED (A)
        random_seed=42,
        batch_size=128,
    )

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    for metric_name, metric_value in sorted(metrics.items()):
        print(f"{metric_name.upper()}: {metric_value:.6f}")
    print("=" * 60)