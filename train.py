import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import gc
import time
import random
import shutil

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)



ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "datasets"

OUTPUT_DIR = ROOT / "outputs"

MODEL_NAME = "GCT_KAN_V1"

TARGET_COLUMNS = [
    "P1_Peak_Load",
    "P8_Night_Energy_Share",
]

LOAD_COLUMNS = [
    f"Day{day:02d}_Slot{slot:02d}"
    for day in range(1, 29)
    for slot in range(1, 49)
]

SEEDS = [42, 123, 2025, 3407, 2026]

INPUT_DIM = 11

HIDDEN_DIM = 16

GRID_SIZE = 5

SPLINE_ORDER = 3

GRID_RANGE = (-3.0, 3.0)

BATCH_SIZE = 64

MAX_EPOCHS = 1000

PATIENCE = 100

MIN_DELTA = 1e-6

LEARNING_RATE = 0.001

WEIGHT_DECAY = 0.001

DROPOUT = 0.1

INNER_VAL_RATIO = 0.15

P1_WEIGHT = 1.0

P8_WEIGHT = 1.0



def select_device():

    print("\n" + "=" * 75)
    print("DEVICE INFORMATION")
    print("=" * 75)

    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():

        candidates = []

        for i in range(torch.cuda.device_count()):

            try:

                name = torch.cuda.get_device_name(i)

                total = (
                    torch.cuda.get_device_properties(i)
                    .total_memory / 1024 ** 3
                )

                try:

                    with torch.cuda.device(i):

                        free, _ = torch.cuda.mem_get_info()

                    free = free / 1024 ** 3

                except Exception:

                    free = 0.0

                print(
                    f"GPU {i}: {name} | "
                    f"Total={total:.2f} GB | "
                    f"Free={free:.2f} GB"
                )

                candidates.append((free, i))

            except Exception as e:

                print(f"GPU {i} error: {e}")

        candidates.sort(reverse=True)

        for _, gpu_id in candidates:

            try:

                device = torch.device(f"cuda:{gpu_id}")

                torch.cuda.set_device(gpu_id)

                torch.cuda.empty_cache()

                x = torch.randn(
                    64, INPUT_DIM, device=device
                )

                layer = nn.Linear(
                    INPUT_DIM, HIDDEN_DIM
                ).to(device)

                y = layer(x)

                y.square().mean().backward()

                torch.cuda.synchronize()

                del x, y, layer

                torch.cuda.empty_cache()

                print(f"\nSelected GPU: {device}")

                return device

            except Exception as e:

                print(f"GPU {gpu_id} failed: {e}")

                gc.collect()

    print("\nNo usable GPU. Using CPU.")

    torch.set_num_threads(
        max(1, min(4, os.cpu_count() or 1))
    )

    return torch.device("cpu")



def set_seed(seed, device):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if device.type == "cuda":

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False



def load_data():

    required_columns = (
        ["Meter_ID"]
        + LOAD_COLUMNS
        + TARGET_COLUMNS
    )

    expected_rows = {
        "train": 2249,
        "val": 482,
    }

    frames = {}

    print("\n" + "=" * 75)
    print("LOADING DATASET")
    print("=" * 75)

    for split in ["train", "val"]:

        path = DATA_DIR / f"{split}.csv"

        if not path.exists():

            raise FileNotFoundError(path)

        df = pd.read_csv(

            path,

            usecols=required_columns,

            dtype={"Meter_ID": str},

        )

        df["Meter_ID"] = df["Meter_ID"].str.strip()

        if len(df) != expected_rows[split]:

            raise ValueError(
                f"{split} sample count error: {len(df)}"
            )

        if df.isna().any().any():

            raise ValueError(
                f"{split} contains missing values"
            )

        if df["Meter_ID"].duplicated().any():

            raise ValueError(
                f"{split} contains duplicate Meter_ID"
            )

        if df["Meter_ID"].eq("").any():

            raise ValueError("Empty Meter_ID")

        x = df[LOAD_COLUMNS].to_numpy(
            dtype=np.float64
        )

        y = df[TARGET_COLUMNS].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(x).all():

            raise ValueError("Invalid load data")

        if not np.isfinite(y).all():

            raise ValueError("Invalid target data")

        if (x < 0).any():

            raise ValueError("Negative load detected")

        if (y[:, 0] < 0).any():

            raise ValueError("Negative P1 detected")

        if ((y[:, 1] < 0) | (y[:, 1] > 1)).any():

            raise ValueError("P8 outside [0, 1]")

        frames[split] = df

        print(f"{split}: {len(df)} samples")

    train_df = frames["train"]

    val_df = frames["val"]

    overlap = (
        set(train_df["Meter_ID"])
        & set(val_df["Meter_ID"])
    )

    if overlap:

        raise ValueError("Train and validation overlap")

    print("Dataset check passed.")

    print("Tariff: NOT USED")

    print("Stimulus: NOT USED")

    print("Target 1:", TARGET_COLUMNS[0])

    print("Target 2:", TARGET_COLUMNS[1])

    return train_df, val_df



def build_features(df):

    x = df[LOAD_COLUMNS].to_numpy(
        dtype=np.float64
    ).reshape(-1, 28, 48)

    dates = pd.date_range(

        start="2009-12-04",

        periods=28,

        freq="D",

    )

    workday_mask = (

        (dates.weekday < 5)

        & (~dates.day.isin([25, 28]))

    )

    workday = x[:, workday_mask, :]

    peak = workday[:, :, 34:38]

    day = np.concatenate(

        [

            workday[:, :, 16:34],

            workday[:, :, 38:46],

        ],

        axis=2,

    )

    night = np.concatenate(

        [

            workday[:, :, 46:48],

            workday[:, :, 0:16],

        ],

        axis=2,

    )

    daily_energy = workday.sum(axis=2)

    total_energy = daily_energy.sum(axis=1)

    if (total_energy <= 0).any():

        raise ValueError(
            "Zero historical energy detected"
        )

    features = pd.DataFrame(index=df.index)

    features["daily_mean"] = (
        daily_energy.mean(axis=1)
    )

    features["daily_std"] = (
        daily_energy.std(axis=1)
    )

    for name, data in [

        ("peak", peak),

        ("day", day),

        ("night", night),

    ]:

        features[f"{name}_mean"] = (
            data.mean(axis=(1, 2))
        )

        features[f"{name}_std"] = (
            data.std(axis=(1, 2))
        )

        features[f"{name}_share"] = (

            data.sum(axis=(1, 2))

            / total_energy

        )

    X = features.to_numpy(dtype=np.float64)

    Y = df[TARGET_COLUMNS].to_numpy(
        dtype=np.float64
    )

    if X.shape[1] != INPUT_DIM:

        raise ValueError(
            f"Expected 11 features, got {X.shape[1]}"
        )

    if not np.isfinite(X).all():

        raise ValueError("Invalid features")

    return X, Y, features.columns.tolist()



def fit_scaler(data):

    mean = data.mean(axis=0)

    std = data.std(axis=0)

    std = np.where(std < 1e-12, 1.0, std)

    return mean, std


def to_tensor(data, device):

    return torch.as_tensor(

        data,

        dtype=torch.float32,

        device=device,

    )



class KANLinear(nn.Module):

    """
    基于 B 样条的 KAN 层。

    输出由两部分构成：
        1. SiLU 基础函数
        2. 可学习 B 样条函数

    使用固定的均匀网格。
    """

    def __init__(

        self,

        in_features,

        out_features,

        grid_size=5,

        spline_order=3,

        grid_range=(-3.0, 3.0),

    ):

        super().__init__()

        self.in_features = in_features

        self.out_features = out_features

        self.grid_size = grid_size

        self.spline_order = spline_order

        self.grid_min = grid_range[0]

        self.grid_max = grid_range[1]

        h = (
            grid_range[1] - grid_range[0]
        ) / grid_size

        grid = (

            torch.arange(

                -spline_order,

                grid_size + spline_order + 1,

                dtype=torch.float32,

            ) * h

            + grid_range[0]

        )

        grid = grid.unsqueeze(0).repeat(
            in_features, 1
        )

        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(

            torch.empty(

                out_features,

                in_features,

            )

        )

        self.spline_weight = nn.Parameter(

            torch.empty(

                out_features,

                in_features,

                grid_size + spline_order,

            )

        )

        self.bias = nn.Parameter(

            torch.zeros(out_features)

        )

        self.base_activation = nn.SiLU()

        self.reset_parameters()

    def reset_parameters(self):

        nn.init.xavier_uniform_(

            self.base_weight

        )

        nn.init.normal_(

            self.spline_weight,

            mean=0.0,

            std=0.05,

        )

        nn.init.zeros_(self.bias)

    def b_splines(self, x):

        """
        Cox-de Boor 递推计算 B 样条基函数。

        输入：
            [batch, in_features]

        输出：
            [batch, in_features,
             grid_size + spline_order]
        """

        grid = self.grid

        x = torch.clamp(

            x,

            min=self.grid_min,

            max=self.grid_max,

        )

        x = x.unsqueeze(-1)

        bases = (

            (x >= grid[:, :-1])

            & (x < grid[:, 1:])

        ).to(x.dtype)

        for k in range(1, self.spline_order + 1):

            left = (

                (x - grid[:, :-(k + 1)])

                / (

                    grid[:, k:-1]

                    - grid[:, :-(k + 1)]

                )

            )

            right = (

                (grid[:, k + 1:] - x)

                / (

                    grid[:, k + 1:]

                    - grid[:, 1:-k]

                )

            )

            bases = (

                left * bases[:, :, :-1]

                + right * bases[:, :, 1:]

            )

        return bases.contiguous()

    def forward(self, x):

        base_output = F.linear(

            self.base_activation(x),

            self.base_weight,

        )

        spline_basis = self.b_splines(x)

        spline_output = F.linear(

            spline_basis.reshape(x.size(0), -1),

            self.spline_weight.reshape(
                self.out_features, -1
            ),

        )

        output = (

            base_output

            + spline_output

            + self.bias

        )

        return output



class GCTKAN(nn.Module):

    def __init__(

        self,

        input_dim=11,

        hidden_dim=16,

    ):

        super().__init__()


        self.shared_kan = KANLinear(

            in_features=input_dim,

            out_features=hidden_dim,

            grid_size=GRID_SIZE,

            spline_order=SPLINE_ORDER,

            grid_range=GRID_RANGE,

        )

        self.shared_dropout = nn.Dropout(DROPOUT)


        self.private_p1 = nn.Sequential(

            nn.Linear(hidden_dim, hidden_dim),

            nn.ReLU(),

        )

        self.private_p8 = nn.Sequential(

            nn.Linear(hidden_dim, hidden_dim),

            nn.ReLU(),

        )


        self.gate_p8_to_p1 = nn.Linear(

            hidden_dim * 2,

            hidden_dim,

        )

        self.gate_p1_to_p8 = nn.Linear(

            hidden_dim * 2,

            hidden_dim,

        )

        self.transfer_p8_to_p1 = nn.Linear(

            hidden_dim,

            hidden_dim,

            bias=False,

        )

        self.transfer_p1_to_p8 = nn.Linear(

            hidden_dim,

            hidden_dim,

            bias=False,

        )

        nn.init.constant_(

            self.gate_p8_to_p1.bias,

            -1.0,

        )

        nn.init.constant_(

            self.gate_p1_to_p8.bias,

            -1.0,

        )


        self.head_p1 = nn.Linear(

            hidden_dim,

            1,

        )

        self.head_p8 = nn.Linear(

            hidden_dim,

            1,

        )

    def forward(self, x, return_gates=False):

        shared = self.shared_kan(x)

        shared = self.shared_dropout(shared)

        h1 = self.private_p1(shared)

        h8 = self.private_p8(shared)

        gate_81 = torch.sigmoid(

            self.gate_p8_to_p1(

                torch.cat([h1, h8], dim=1)

            )

        )

        gate_18 = torch.sigmoid(

            self.gate_p1_to_p8(

                torch.cat([h8, h1], dim=1)

            )

        )

        fused_p1 = (

            h1

            + gate_81

            * self.transfer_p8_to_p1(h8)

        )

        fused_p8 = (

            h8

            + gate_18

            * self.transfer_p1_to_p8(h1)

        )

        pred_p1 = self.head_p1(fused_p1)

        pred_p8 = self.head_p8(fused_p8)

        prediction = torch.cat(

            [pred_p1, pred_p8],

            dim=1,

        )

        if return_gates:

            return prediction, gate_81, gate_18

        return prediction



def joint_loss(prediction, target):

    loss_p1 = F.mse_loss(

        prediction[:, 0],

        target[:, 0],

    )

    loss_p8 = F.mse_loss(

        prediction[:, 1],

        target[:, 1],

    )

    loss = (

        P1_WEIGHT * loss_p1

        + P8_WEIGHT * loss_p8

    )

    return loss



def build_optimizer(model):

    gate_params = []

    other_params = []

    for name, param in model.named_parameters():

        if "gate_" in name:

            gate_params.append(param)

        else:

            other_params.append(param)

    optimizer = torch.optim.AdamW(

        [

            {

                "params": other_params,

                "weight_decay": WEIGHT_DECAY,

            },

            {

                "params": gate_params,

                "weight_decay": 0.0,

            },

        ],

        lr=LEARNING_RATE,

    )

    return optimizer



def fit_model(

    X_train,

    Y_train,

    seed,

    device,

    epochs,

    X_inner_val=None,

    Y_inner_val=None,

):

    set_seed(seed, device)

    use_early_stopping = X_inner_val is not None

    x_mean, x_std = fit_scaler(X_train)

    y_mean, y_std = fit_scaler(Y_train)

    X_scaled = (X_train - x_mean) / x_std

    Y_scaled = (Y_train - y_mean) / y_std

    X_tensor = to_tensor(X_scaled, device)

    Y_tensor = to_tensor(Y_scaled, device)

    if use_early_stopping:

        X_inner_tensor = to_tensor(

            (X_inner_val - x_mean) / x_std,

            device,

        )

        Y_inner_tensor = to_tensor(

            (Y_inner_val - y_mean) / y_std,

            device,

        )

    model = GCTKAN(

        input_dim=INPUT_DIM,

        hidden_dim=HIDDEN_DIM,

    ).to(device)

    optimizer = build_optimizer(model)

    best_loss = float("inf")

    best_epoch = 0

    wait = 0

    n_samples = len(X_train)

    stage = (

        "Early Stopping"

        if use_early_stopping

        else "Final Training"

    )

    progress = tqdm(

        range(1, epochs + 1),

        desc=f"Seed {seed} | {stage}",

        dynamic_ncols=True,

        mininterval=0.5,

        leave=True,

    )

    for epoch in progress:

        model.train()

        permutation = torch.randperm(

            n_samples,

            device=device,

        )

        running_loss = torch.zeros(

            (),

            device=device,

        )

        for start in range(

            0,

            n_samples,

            BATCH_SIZE,

        ):

            idx = permutation[
                start:start + BATCH_SIZE
            ]

            xb = X_tensor[idx]

            yb = Y_tensor[idx]

            optimizer.zero_grad(set_to_none=True)

            prediction = model(xb)

            loss = joint_loss(prediction, yb)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=5.0,

            )

            optimizer.step()

            running_loss += (

                loss.detach() * len(idx)

            )

        train_loss = (

            running_loss.item() / n_samples

        )

        if not np.isfinite(train_loss):

            raise FloatingPointError(

                "Training loss is NaN or Inf"

            )

        if use_early_stopping:

            model.eval()

            with torch.no_grad():

                inner_pred = model(X_inner_tensor)

                val_loss = joint_loss(

                    inner_pred,

                    Y_inner_tensor,

                ).item()

            if not np.isfinite(val_loss):

                raise FloatingPointError(

                    "Validation loss is NaN or Inf"

                )

            if val_loss < best_loss - MIN_DELTA:

                best_loss = val_loss

                best_epoch = epoch

                wait = 0

            else:

                wait += 1

            progress.set_postfix(

                Train=f"{train_loss:.5f}",

                Val=f"{val_loss:.5f}",

                Best=f"{best_loss:.5f}",

                Epoch=best_epoch,

                Wait=wait,

                refresh=False,

            )

            if wait >= PATIENCE:

                break

        else:

            best_epoch = epoch

            progress.set_postfix(

                Train=f"{train_loss:.5f}",

                refresh=False,

            )

    progress.close()

    scalers = {

        "x_mean": x_mean,

        "x_std": x_std,

        "y_mean": y_mean,

        "y_std": y_std,

    }

    model.eval()

    return model, scalers, best_epoch



def train_one_seed(

    X_train,

    Y_train,

    X_val,

    seed,

    device,

):

    start_time = time.time()


    rng = np.random.RandomState(seed)

    indices = rng.permutation(len(X_train))

    n_inner_val = int(

        len(X_train) * INNER_VAL_RATIO

    )

    inner_val_idx = indices[:n_inner_val]

    inner_train_idx = indices[n_inner_val:]

    early_model, _, best_epoch = fit_model(

        X_train=X_train[inner_train_idx],

        Y_train=Y_train[inner_train_idx],

        X_inner_val=X_train[inner_val_idx],

        Y_inner_val=Y_train[inner_val_idx],

        seed=seed,

        device=device,

        epochs=MAX_EPOCHS,

    )

    print(f"\nBest epoch: {best_epoch}")

    del early_model

    gc.collect()

    if device.type == "cuda":

        torch.cuda.empty_cache()


    model, scalers, _ = fit_model(

        X_train=X_train,

        Y_train=Y_train,

        seed=seed,

        device=device,

        epochs=best_epoch,

    )


    X_val_scaled = (

        (X_val - scalers["x_mean"])

        / scalers["x_std"]

    )

    X_val_tensor = to_tensor(

        X_val_scaled,

        device,

    )

    model.eval()

    with torch.no_grad():

        pred_scaled, gate_81, gate_18 = model(

            X_val_tensor,

            return_gates=True,

        )

    prediction = (

        pred_scaled.cpu().numpy()

        * scalers["y_std"]

        + scalers["y_mean"]

    )

    if not np.isfinite(prediction).all():

        raise FloatingPointError(

            "Prediction contains NaN or Inf"

        )

    gate_81 = gate_81.cpu().numpy()

    gate_18 = gate_18.cpu().numpy()

    gate_info = {

        "seed": seed,

        "P8_to_P1_mean": gate_81.mean(),

        "P8_to_P1_std": gate_81.std(),

        "P8_to_P1_min": gate_81.min(),

        "P8_to_P1_max": gate_81.max(),

        "P1_to_P8_mean": gate_18.mean(),

        "P1_to_P8_std": gate_18.std(),

        "P1_to_P8_min": gate_18.min(),

        "P1_to_P8_max": gate_18.max(),

        "P8_to_P1_resident_std": (

            gate_81.std(axis=0).mean()

        ),

        "P1_to_P8_resident_std": (

            gate_18.std(axis=0).mean()

        ),

    }

    gate_resident = {

        "P8_to_P1": gate_81.mean(axis=1),

        "P1_to_P8": gate_18.mean(axis=1),

    }

    elapsed = time.time() - start_time

    return (

        prediction,

        model,

        scalers,

        best_epoch,

        gate_info,

        gate_resident,

        elapsed,

    )



def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    valid = y_true != 0
    mape = (100.0 * np.mean(np.abs((y_true[valid] - y_pred[valid]) / y_true[valid]))
            if np.any(valid) else float("nan"))
    return {"MAE": float(mae), "RMSE": float(rmse), "MAPE": float(mape)}



def main():

    total_start = time.time()

    print("\n" + "=" * 80)

    print("GCT-KAN V1")

    print("Gated Cross-Task Kolmogorov-Arnold Network")

    print("P1 + P8 Joint Prediction")

    print("=" * 80)

    device = select_device()

    train_df, val_df = load_data()

    X_train, Y_train, feature_names = build_features(

        train_df

    )

    X_val, Y_val, _ = build_features(

        val_df

    )

    print("\n" + "=" * 80)

    print("EXPERIMENT CONFIGURATION")

    print("=" * 80)

    print("Model:", MODEL_NAME)

    print("Device:", device)

    print("Train shape:", X_train.shape)

    print("Validation shape:", X_val.shape)

    print("Input dimension:", INPUT_DIM)

    print("Hidden dimension:", HIDDEN_DIM)

    print("Output dimension:", 2)

    print("Grid size:", GRID_SIZE)

    print("Spline order:", SPLINE_ORDER)

    print("Grid range:", GRID_RANGE)

    print("Dropout:", DROPOUT)

    print("Optimizer: AdamW")

    print("Learning rate:", LEARNING_RATE)

    print("Weight decay:", WEIGHT_DECAY)

    print("Batch size:", BATCH_SIZE)

    print("Maximum epochs:", MAX_EPOCHS)

    print("Patience:", PATIENCE)

    print("Seeds:", SEEDS)

    print("\nInput features:")

    for i, name in enumerate(feature_names, start=1):

        print(f"  {i:02d}. {name}")

    temp_model = GCTKAN(

        input_dim=INPUT_DIM,

        hidden_dim=HIDDEN_DIM,

    )

    print("\n" + "=" * 80)

    print("MODEL STRUCTURE")

    print("=" * 80)

    print(temp_model)

    parameter_count = sum(

        p.numel()

        for p in temp_model.parameters()

        if p.requires_grad

    )

    print("\nTrainable parameters:", parameter_count)

    with torch.no_grad():

        check_x = torch.linspace(

            -3.0,

            3.0,

            steps=100,

        ).unsqueeze(1).repeat(1, INPUT_DIM)

        basis = temp_model.shared_kan.b_splines(

            check_x

        )

        basis_error = (

            basis.sum(dim=-1) - 1.0

        ).abs().max().item()

        print(

            f"B-spline basis check error: "

            f"{basis_error:.8f}"

        )

        if basis_error > 1e-4:

            raise RuntimeError(

                "B-spline basis check failed"

            )

    del temp_model


    timestamp = datetime.now().strftime(

        "%Y%m%d_%H%M%S_%f"

    )

    run_dir = OUTPUT_DIR / (

        f"{MODEL_NAME}_{timestamp}"

    )

    run_dir.mkdir(

        parents=True,

        exist_ok=False,

    )

    print("\nOutput directory:", run_dir)

    shutil.copyfile(

        __file__,

        run_dir / "train.py",

    )

    metrics_rows = []

    gate_rows = []

    prediction_df = pd.DataFrame({

        "Meter_ID": val_df["Meter_ID"].values,

        "P1_true": Y_val[:, 0],

        "P8_true": Y_val[:, 1],

    })

    gate_df = pd.DataFrame({

        "Meter_ID": val_df["Meter_ID"].values,

    })


    for seed_index, seed in enumerate(

        SEEDS,

        start=1,

    ):

        print("\n" + "=" * 80)

        print(

            f"EXPERIMENT {seed_index}/{len(SEEDS)}"

            f" | SEED = {seed}"

        )

        print("=" * 80)

        (

            prediction,

            model,

            scalers,

            best_epoch,

            gate_info,

            gate_resident,

            elapsed,

        ) = train_one_seed(

            X_train=X_train,

            Y_train=Y_train,

            X_val=X_val,

            seed=seed,

            device=device,

        )

        gate_rows.append(gate_info)

        gate_df[f"P8_to_P1_seed_{seed}"] = (

            gate_resident["P8_to_P1"]

        )

        gate_df[f"P1_to_P8_seed_{seed}"] = (

            gate_resident["P1_to_P8"]

        )

        print("\nValidation results:")

        for target_index, target_name in enumerate(

            ["P1", "P8"]

        ):

            metrics = calculate_metrics(

                Y_val[:, target_index],

                prediction[:, target_index],

            )

            row = {

                "model": MODEL_NAME,

                "seed": seed,

                "target": target_name,

                "best_epoch": best_epoch,

                "MAE": metrics["MAE"],

                "RMSE": metrics["RMSE"],

                "MAPE": metrics["MAPE"],

                "time_seconds": elapsed,

            }

            metrics_rows.append(row)

            prediction_df[

                f"{target_name}_pred_seed_{seed}"

            ] = prediction[:, target_index]

            print(

                f"{target_name} | "

                f"MAE = {metrics['MAE']:.6f} | "

                f"RMSE = {metrics['RMSE']:.6f} | "

                f"MAPE = {metrics['MAPE']:.4f}%"

            )

        print("\nGate statistics:")

        print(

            f"P8 -> P1 | "

            f"Mean = {gate_info['P8_to_P1_mean']:.6f} | "

            f"Std = {gate_info['P8_to_P1_std']:.6f}"

        )

        print(

            f"P1 -> P8 | "

            f"Mean = {gate_info['P1_to_P8_mean']:.6f} | "

            f"Std = {gate_info['P1_to_P8_std']:.6f}"

        )

        print(

            f"Training time: {elapsed:.2f} seconds"

        )


        pd.DataFrame(metrics_rows).to_csv(

            run_dir / "metrics_by_seed.csv",

            index=False,

        )

        pd.DataFrame(gate_rows).to_csv(

            run_dir / "gate_statistics.csv",

            index=False,

        )

        prediction_df.to_csv(

            run_dir / "val_predictions.csv",

            index=False,

        )

        gate_df.to_csv(

            run_dir / "resident_gates.csv",

            index=False,

        )

        torch.save(

            {

                "model_name": MODEL_NAME,

                "model_state_dict": model.cpu().state_dict(),

                "seed": seed,

                "best_epoch": best_epoch,

                "feature_names": feature_names,

                "target_names": TARGET_COLUMNS,

                "input_dim": INPUT_DIM,

                "hidden_dim": HIDDEN_DIM,

                "grid_size": GRID_SIZE,

                "spline_order": SPLINE_ORDER,

                "grid_range": GRID_RANGE,

                "scalers": {

                    k: torch.from_numpy(v)

                    for k, v in scalers.items()

                },

            },

            run_dir / f"model_seed_{seed}.pth",

        )

        del model

        gc.collect()

        if device.type == "cuda":

            torch.cuda.empty_cache()


    metrics_df = pd.DataFrame(metrics_rows)

    summary = (

        metrics_df

        .groupby(["model", "target"])[

            ["MAE", "RMSE", "MAPE"]

        ]

        .agg(["mean", "std"])

    )

    summary.columns = [

        f"{metric}_{stat}"

        for metric, stat in summary.columns

    ]

    summary = summary.reset_index()

    summary.to_csv(

        run_dir / "metrics_summary.csv",

        index=False,

    )

    print("\n" + "=" * 100)

    print("FINAL VALIDATION RESULTS")

    print("=" * 100)

    print(

        summary.to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}",

        )

    )


    print("\n" + "=" * 80)

    print("BEST RESULTS BY RMSE")

    print("=" * 80)

    for target in ["P1", "P8"]:

        subset = metrics_df[

            metrics_df["target"] == target

        ]

        best_row = subset.loc[

            subset["RMSE"].idxmin()

        ]

        print(

            f"{target} | "

            f"Seed = {int(best_row['seed'])} | "

            f"MAE = {best_row['MAE']:.6f} | "

            f"RMSE = {best_row['RMSE']:.6f} | "

            f"MAPE = {best_row['MAPE']:.4f}%"

        )


    gate_summary = pd.DataFrame(gate_rows)

    print("\n" + "=" * 80)

    print("FINAL GATE STATISTICS")

    print("=" * 80)

    print(

        "P8 -> P1 mean:",

        f"{gate_summary['P8_to_P1_mean'].mean():.6f}",

    )

    print(

        "P1 -> P8 mean:",

        f"{gate_summary['P1_to_P8_mean'].mean():.6f}",

    )

    print(

        "P8 -> P1 resident std:",

        f"{gate_summary['P8_to_P1_resident_std'].mean():.6f}",

    )

    print(

        "P1 -> P8 resident std:",

        f"{gate_summary['P1_to_P8_resident_std'].mean():.6f}",

    )

    total_elapsed = time.time() - total_start

    print("\n" + "=" * 80)

    print("EXPERIMENT FINISHED")

    print("=" * 80)

    print(

        f"Total time: {total_elapsed / 60:.2f} minutes"

    )

    print("Results saved to:", run_dir)


if __name__ == "__main__":

    main()
