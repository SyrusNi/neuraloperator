from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..transforms.data_processors import DefaultDataProcessor
from ..transforms.normalizers import UnitGaussianNormalizer
from neuralop.utils import get_project_root


def _require_h5py():
    try:
        import h5py
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "NavierStokes3D datasets that read MATLAB 7.3 files require h5py. "
            "Install it in your environment, e.g. `python -m pip install h5py`."
        ) from exc
    return h5py


def _default_reduce_dims(encoding: str):
    if encoding == "pixel-wise":
        return [0]
    if encoding == "channel-wise":
        return [0, 2, 3, 4]
    raise ValueError(f"Expected encoding in ['channel-wise', 'pixel-wise'], got {encoding}")


def _compact_to_fno_input(x_hist: torch.Tensor, t_out: int) -> torch.Tensor:
    """Convert compact history (H, W, T_in) to FNO-3D input (T_in, H, W, T_out)."""
    x = x_hist.unsqueeze(2).repeat(1, 1, t_out, 1)
    return x.permute(3, 0, 1, 2).contiguous().to(torch.float32)


class _NavierStokes3DMatSplit(Dataset):
    """Lazy HDF5-backed split for the original FNO-3D Navier-Stokes data."""

    def __init__(
        self,
        data_path: Union[str, Path],
        sample_offset: int,
        num_samples: int,
        t_in: int,
        t_out: int,
        dataset_key: str = "u",
    ):
        self.data_path = Path(data_path)
        self.sample_offset = sample_offset
        self.num_samples = num_samples
        self.t_in = t_in
        self.t_out = t_out
        self.dataset_key = dataset_key
        self._file = None
        self._u = None

    def __len__(self):
        return self.num_samples

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        state["_u"] = None
        return state

    def _ensure_open(self):
        if self._u is None:
            h5py = _require_h5py()
            self._file = h5py.File(self.data_path, "r")
            self._u = self._file[self.dataset_key]

    def __getitem__(self, index):
        self._ensure_open()
        sample_index = self.sample_offset + index
        trajectory_t_hw = self._u[..., sample_index]
        trajectory_hwt = torch.from_numpy(np.ascontiguousarray(np.transpose(trajectory_t_hw, (1, 2, 0)))).to(torch.float32)

        x_hist = trajectory_hwt[..., : self.t_in]
        y_future = trajectory_hwt[..., self.t_in : self.t_in + self.t_out]

        x = _compact_to_fno_input(x_hist, self.t_out)
        y = y_future.unsqueeze(0).contiguous().to(torch.float32)
        return {"x": x, "y": y}


class _NavierStokes3DPTSplit(Dataset):
    """PT-backed split where compact tensors are stored as x=(N,H,W,T_in), y=(N,H,W,T_out)."""

    def __init__(self, x_hist: torch.Tensor, y_future: torch.Tensor):
        if x_hist.shape[0] != y_future.shape[0]:
            raise ValueError(
                f"Expected x and y to share batch size, got {tuple(x_hist.shape)} and {tuple(y_future.shape)}"
            )
        self.x_hist = x_hist
        self.y_future = y_future
        self.t_out = int(y_future.shape[-1])

    def __len__(self):
        return int(self.x_hist.shape[0])

    def __getitem__(self, index):
        x_hist = self.x_hist[index].to(torch.float32)
        y_future = self.y_future[index].to(torch.float32)
        x = _compact_to_fno_input(x_hist, self.t_out)
        y = y_future.unsqueeze(0).contiguous()
        return {"x": x, "y": y}


class NavierStokes3DDataset:
    """Dataset wrapper for the original FNO-3D Navier-Stokes MATLAB trajectories."""

    def __init__(
        self,
        data_path: Union[str, Path],
        n_train: int,
        n_tests: List[int],
        batch_size: int,
        test_batch_sizes: List[int],
        t_in: int = 10,
        t_out: Optional[int] = None,
        encode_input: bool = False,
        encode_output: bool = True,
        encoding: str = "channel-wise",
        dataset_key: str = "u",
        fit_batch_size: int = 32,
    ):
        self.data_path = Path(data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Could not find Navier-Stokes 3D data at {self.data_path}")
        if len(n_tests) != len(test_batch_sizes):
            raise ValueError(
                f"Expected len(n_tests) == len(test_batch_sizes), got {len(n_tests)} and {len(test_batch_sizes)}"
            )

        self.batch_size = batch_size
        self.test_batch_sizes = test_batch_sizes
        self.n_train = n_train
        self.n_tests = n_tests
        self.encoding = encoding
        self.dataset_key = dataset_key
        self.fit_batch_size = fit_batch_size

        self._metadata = self._inspect_file()
        self.total_steps = self._metadata["shape"][0]
        self.spatial_size = tuple(self._metadata["shape"][1:3])
        self.total_samples = self._metadata["shape"][3]

        self.t_in = t_in
        self.t_out = self.total_steps - t_in if t_out is None else t_out
        if self.t_in <= 0 or self.t_out <= 0:
            raise ValueError(f"Expected positive t_in/t_out, got t_in={self.t_in}, t_out={self.t_out}")
        if self.t_in + self.t_out > self.total_steps:
            raise ValueError(
                f"Requested t_in + t_out = {self.t_in + self.t_out}, but file only contains {self.total_steps} steps"
            )

        self._train_db, self._test_dbs = self._build_splits()
        self._data_processor = self._build_data_processor(
            encode_input=encode_input,
            encode_output=encode_output,
        )

    def _inspect_file(self):
        h5py = _require_h5py()
        with h5py.File(self.data_path, "r") as f:
            if self.dataset_key not in f:
                raise KeyError(
                    f"Expected dataset key '{self.dataset_key}' in {self.data_path}, found keys {list(f.keys())}"
                )
            dataset = f[self.dataset_key]
            if len(dataset.shape) != 4:
                raise ValueError(
                    f"Expected '{self.dataset_key}' to have 4 dims (T, H, W, N), got shape {dataset.shape}"
                )
            return {"shape": tuple(int(v) for v in dataset.shape), "dtype": str(dataset.dtype)}

    def _build_splits(self):
        total_requested = self.n_train + sum(self.n_tests)
        if total_requested > self.total_samples:
            raise ValueError(
                f"Requested n_train + sum(n_tests) = {total_requested}, but file only has {self.total_samples} samples"
            )

        test_dbs = {}
        test_end = self.total_samples
        for split_idx, n_test in enumerate(reversed(self.n_tests)):
            start = test_end - n_test
            split_name = f"{self.spatial_size[0]}x{self.spatial_size[1]}x{self.t_out}"
            if len(self.n_tests) > 1:
                split_name = f"{split_name}_test{len(self.n_tests) - split_idx - 1}"
            test_dbs[split_name] = _NavierStokes3DMatSplit(
                data_path=self.data_path,
                sample_offset=start,
                num_samples=n_test,
                t_in=self.t_in,
                t_out=self.t_out,
                dataset_key=self.dataset_key,
            )
            test_end = start

        train_db = _NavierStokes3DMatSplit(
            data_path=self.data_path,
            sample_offset=0,
            num_samples=self.n_train,
            t_in=self.t_in,
            t_out=self.t_out,
            dataset_key=self.dataset_key,
        )
        return train_db, dict(reversed(list(test_dbs.items())))

    def _build_data_processor(self, encode_input: bool, encode_output: bool):
        input_encoder = None
        output_encoder = None
        reduce_dims = _default_reduce_dims(self.encoding)

        if encode_input:
            input_encoder = UnitGaussianNormalizer(dim=reduce_dims)
        if encode_output:
            output_encoder = UnitGaussianNormalizer(dim=reduce_dims)

        if not encode_input and not encode_output:
            return DefaultDataProcessor(in_normalizer=None, out_normalizer=None)

        for start in range(0, self.n_train, self.fit_batch_size):
            batch_size = min(self.fit_batch_size, self.n_train - start)
            x_batch, y_batch = self._load_contiguous_batch(start, batch_size)
            if input_encoder is not None:
                input_encoder.partial_fit(x_batch)
            if output_encoder is not None:
                output_encoder.partial_fit(y_batch)

        return DefaultDataProcessor(in_normalizer=input_encoder, out_normalizer=output_encoder)

    def _load_contiguous_batch(self, sample_offset: int, num_samples: int):
        h5py = _require_h5py()
        with h5py.File(self.data_path, "r") as f:
            u = f[self.dataset_key]
            raw = u[..., sample_offset : sample_offset + num_samples]

        trajectories = torch.from_numpy(np.ascontiguousarray(np.transpose(raw, (3, 1, 2, 0)))).to(torch.float32)
        x_hist = trajectories[..., : self.t_in]
        y_future = trajectories[..., self.t_in : self.t_in + self.t_out]
        x = x_hist.unsqueeze(3).repeat(1, 1, 1, self.t_out, 1)
        x = x.permute(0, 4, 1, 2, 3).contiguous().to(torch.float32)
        y = y_future.unsqueeze(1).contiguous().to(torch.float32)
        return x, y

    @property
    def train_db(self):
        return self._train_db

    @property
    def test_dbs(self):
        return self._test_dbs

    @property
    def data_processor(self):
        return self._data_processor


class NavierStokes3DPTDataset:
    """Dataset wrapper for split train/test PT files.

    Each PT file stores compact tensors:
    * `x`: (N, H, W, T_in)
    * `y`: (N, H, W, T_out)
    """

    def __init__(
        self,
        train_path: Union[str, Path],
        test_paths: Sequence[Union[str, Path]],
        batch_size: int,
        test_batch_sizes: List[int],
        n_train: Optional[int] = None,
        n_tests: Optional[List[int]] = None,
        encode_input: bool = False,
        encode_output: bool = True,
        encoding: str = "channel-wise",
        fit_batch_size: int = 32,
    ):
        self.train_path = Path(train_path)
        self.test_paths = [Path(p) for p in test_paths]
        if len(self.test_paths) != len(test_batch_sizes):
            raise ValueError(
                f"Expected len(test_paths) == len(test_batch_sizes), got {len(self.test_paths)} and {len(test_batch_sizes)}"
            )
        if n_tests is not None and len(n_tests) != len(self.test_paths):
            raise ValueError(
                f"Expected len(n_tests) == len(test_paths), got {len(n_tests)} and {len(self.test_paths)}"
            )

        self.batch_size = batch_size
        self.test_batch_sizes = test_batch_sizes
        self.encoding = encoding
        self.fit_batch_size = fit_batch_size

        train_payload = torch.load(self.train_path, map_location="cpu")
        self.train_x = train_payload["x"].to(torch.float32)
        self.train_y = train_payload["y"].to(torch.float32)
        self.t_in = int(self.train_x.shape[-1])
        self.t_out = int(self.train_y.shape[-1])
        self.spatial_size = tuple(int(v) for v in self.train_x.shape[1:3])

        if self.train_x.ndim != 4 or self.train_y.ndim != 4:
            raise ValueError(
                f"Expected compact PT tensors x/y with shape (N,H,W,T), got {tuple(self.train_x.shape)} and {tuple(self.train_y.shape)}"
            )

        if n_train is not None:
            self.train_x = self.train_x[:n_train]
            self.train_y = self.train_y[:n_train]

        self.test_payloads = []
        for idx, test_path in enumerate(self.test_paths):
            payload = torch.load(test_path, map_location="cpu")
            x = payload["x"].to(torch.float32)
            y = payload["y"].to(torch.float32)
            if n_tests is not None:
                x = x[: n_tests[idx]]
                y = y[: n_tests[idx]]
            self.test_payloads.append((x, y))

        self._train_db, self._test_dbs = self._build_splits()
        self._data_processor = self._build_data_processor(
            encode_input=encode_input,
            encode_output=encode_output,
        )

    def _build_splits(self):
        train_db = _NavierStokes3DPTSplit(self.train_x, self.train_y)
        test_dbs = {}
        for idx, (xy, test_path) in enumerate(zip(self.test_payloads, self.test_paths)):
            x, y = xy
            split_name = f"{self.spatial_size[0]}x{self.spatial_size[1]}x{self.t_out}"
            if len(self.test_payloads) > 1:
                split_name = f"{split_name}_test{idx}"
            test_dbs[split_name] = _NavierStokes3DPTSplit(x, y)
        return train_db, test_dbs

    def _build_data_processor(self, encode_input: bool, encode_output: bool):
        input_encoder = None
        output_encoder = None
        reduce_dims = _default_reduce_dims(self.encoding)

        if encode_input:
            input_encoder = UnitGaussianNormalizer(dim=reduce_dims)
        if encode_output:
            output_encoder = UnitGaussianNormalizer(dim=reduce_dims)

        if not encode_input and not encode_output:
            return DefaultDataProcessor(in_normalizer=None, out_normalizer=None)

        for start in range(0, self.train_x.shape[0], self.fit_batch_size):
            end = min(self.train_x.shape[0], start + self.fit_batch_size)
            x_hist = self.train_x[start:end]
            y_future = self.train_y[start:end]
            x = x_hist.unsqueeze(3).repeat(1, 1, 1, self.t_out, 1)
            x = x.permute(0, 4, 1, 2, 3).contiguous().to(torch.float32)
            y = y_future.unsqueeze(1).contiguous().to(torch.float32)
            if input_encoder is not None:
                input_encoder.partial_fit(x)
            if output_encoder is not None:
                output_encoder.partial_fit(y)

        return DefaultDataProcessor(in_normalizer=input_encoder, out_normalizer=output_encoder)

    @property
    def train_db(self):
        return self._train_db

    @property
    def test_dbs(self):
        return self._test_dbs

    @property
    def data_processor(self):
        return self._data_processor


example_3d_mat_path = get_project_root() / "data/PDE/NS_3d/ns_V1e-3_N5000_T50.mat"
example_3d_train_pt_path = get_project_root() / "data/PDE/NS_3d/ns_V1e-3_N5000_T50_train.pt"
example_3d_test_pt_path = get_project_root() / "data/PDE/NS_3d/ns_V1e-3_N5000_T50_test.pt"


def load_navier_stokes_3d(
    n_train: int,
    n_tests: List[int],
    batch_size: int,
    test_batch_sizes: List[int],
    data_path: Union[str, Path] = example_3d_mat_path,
    t_in: int = 10,
    t_out: Optional[int] = None,
    encode_input: bool = False,
    encode_output: bool = True,
    encoding: str = "channel-wise",
    num_workers: int = 0,
    dataset_key: str = "u",
    fit_batch_size: int = 32,
):
    dataset = NavierStokes3DDataset(
        data_path=data_path,
        n_train=n_train,
        n_tests=n_tests,
        batch_size=batch_size,
        test_batch_sizes=test_batch_sizes,
        t_in=t_in,
        t_out=t_out,
        encode_input=encode_input,
        encode_output=encode_output,
        encoding=encoding,
        dataset_key=dataset_key,
        fit_batch_size=fit_batch_size,
    )

    train_loader = DataLoader(
        dataset.train_db,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
    )
    test_loaders = {}
    for (name, test_db), test_batch_size in zip(dataset.test_dbs.items(), test_batch_sizes):
        test_loaders[name] = DataLoader(
            test_db,
            batch_size=test_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=False,
        )
    return train_loader, test_loaders, dataset.data_processor


def load_navier_stokes_3d_pt(
    batch_size: int,
    test_batch_sizes: List[int],
    train_path: Union[str, Path] = example_3d_train_pt_path,
    test_paths: Optional[Sequence[Union[str, Path]]] = None,
    n_train: Optional[int] = None,
    n_tests: Optional[List[int]] = None,
    encode_input: bool = False,
    encode_output: bool = True,
    encoding: str = "channel-wise",
    num_workers: int = 0,
    fit_batch_size: int = 32,
):
    """Load split train/test PT Navier-Stokes 3D trajectories as dataloaders."""
    if test_paths is None:
        test_paths = [example_3d_test_pt_path]

    dataset = NavierStokes3DPTDataset(
        train_path=train_path,
        test_paths=test_paths,
        batch_size=batch_size,
        test_batch_sizes=test_batch_sizes,
        n_train=n_train,
        n_tests=n_tests,
        encode_input=encode_input,
        encode_output=encode_output,
        encoding=encoding,
        fit_batch_size=fit_batch_size,
    )

    train_loader = DataLoader(
        dataset.train_db,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
    )
    test_loaders = {}
    for (name, test_db), test_batch_size in zip(dataset.test_dbs.items(), test_batch_sizes):
        test_loaders[name] = DataLoader(
            test_db,
            batch_size=test_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=False,
        )
    return train_loader, test_loaders, dataset.data_processor
