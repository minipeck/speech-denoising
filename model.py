from pathlib import Path

import numpy as np

from torch import nn

import torch

from torch.utils.data import Dataset

from denoise_lab import STFTConfig, read_audio, mix_at_snr, stft
from noise import NoiseGenerator
from denoise_lab import SAMPLE_RATE
from denoise_lab import read_manifest, resolve_audio
import copy
from denoise_lab import istft, validate_audio
from torch.utils.data import DataLoader, Subset

class FFN(nn.Module):
    def __init__(
    self,
    n_features=257,
    hidden_sizes=(256, 128),
    dropout=0.0,
    ):
        super().__init__()

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout должен быть в диапазоне [0, 1)")

        layers = []
        in_features = n_features

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.LeakyReLU(negative_slope=0.01))
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
            in_features = hidden_size

        layers.append(nn.Linear(in_features, n_features))
        layers.append(nn.Softplus())

        self.network = nn.Sequential(*layers)

        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)

        for layer in self.network[:-2]:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(
                    layer.weight,
                    a=0.01,
                    nonlinearity="leaky_relu",
                )

        nn.init.xavier_normal_(self.network[-2].weight)

    def forward(self, x):
        return self.network(x)

class CNN(nn.Module):
    def __init__(self, residual=False, wide_context=False):
        super().__init__()
        self.residual = residual

        frequency_dilations = (
            (1, 3, 9) if wide_context else (1, 1, 1)
        )
        channels = (1, 16, 32, 1)
        layers = []

        for i, dilation in enumerate(frequency_dilations):
            layers.append(
                nn.Conv2d(
                    channels[i],
                    channels[i + 1],
                    kernel_size=3,
                    padding=(1, dilation),
                    dilation=(1, dilation),
                )
            )

            if i < 2:
                layers.append(
                    nn.LeakyReLU(negative_slope=0.01)
                )
            else:
                layers.append(
                    nn.Identity() if residual else nn.Softplus()
                )

        self.network = nn.Sequential(*layers)

        if residual:
            nn.init.zeros_(self.network[-2].weight)
            nn.init.zeros_(self.network[-2].bias)

    def forward(self, x):
        prediction = self.network(x)

        if self.residual:
            return torch.clamp_min(x + prediction, 0.0)

        return prediction

class TrainSpeechDataset(Dataset):
    def __init__(
        self,
        files,
        stft_config,
        noise_config=None,
        snrs=(-5, 0, 5, 10, 15),
        seed=42,
    ):
        self.files = list(files)
        self.stft_config = stft_config
        self.noise_generator = NoiseGenerator(noise_config)
        self.snrs = tuple(snrs)
        self.rng = np.random.default_rng(seed)

        if not self.files:
            raise ValueError("Список train-записей пуст")

        if not self.snrs or not np.isfinite(self.snrs).all():
            raise ValueError("Нужен непустой список конечных SNR")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        clean = read_audio(self.files[index])

        noise = self.noise_generator.generate(
            num_samples=len(clean),
            sample_rate=SAMPLE_RATE,
            rng=self.rng,
        )

        snr_db = float(self.rng.choice(self.snrs))

        noisy, target, _ = mix_at_snr(
            clean,
            noise,
            snr_db,
        )

        noisy_spectrum = stft(
            torch.from_numpy(noisy),
            self.stft_config,
        )
        target_spectrum = stft(
            torch.from_numpy(target),
            self.stft_config,
        )

        x = torch.log1p(noisy_spectrum.abs())
        y = torch.log1p(target_spectrum.abs())

        return x, y

class ValidationSpeechDataset(Dataset):
    def __init__(self, manifest_path, stft_config):
        self.manifest_path = Path(manifest_path)
        self.stft_config = stft_config

        rows = read_manifest(self.manifest_path)

        self.pairs = [
            (
                resolve_audio(self.manifest_path, row, "noisy"),
                resolve_audio(self.manifest_path, row, "clean"),
            )
            for row in rows
        ]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        noisy_path, clean_path = self.pairs[index]

        noisy = read_audio(noisy_path)
        target = read_audio(clean_path)

        if noisy.shape != target.shape:
            raise ValueError("Длины noisy и clean не совпадают")

        noisy_spectrum = stft(
            torch.from_numpy(noisy),
            self.stft_config,
        )
        target_spectrum = stft(
            torch.from_numpy(target),
            self.stft_config,
        )

        x = torch.log1p(noisy_spectrum.abs())
        y = torch.log1p(target_spectrum.abs())

        return x, y
        
class Model:
    def fit(self, train_files: list[Path], val_files: list[Path], config: dict) -> None:
        """Обучите выбранную сеть и выберите настройки только на train/validation.

        train_files и val_files — чистые mono WAV 16 kHz разных дикторов.
        Шумы/пары создавайте самостоятельно. config содержит seed и параметры.
        
        Реализуйте (возьмите из своей hw07):
        - Training loop с validation
        - Dataset/DataLoader для (noisy, clean) пар
        - Архитектуры FFN, затем CNN для спектральных признаков
        - Выбор архитектуры по config["architecture"]: "ffn" или "cnn"
        - Оптимизацию и выбор checkpoint по validation
        - Сохранение истории train/validation loss
        
        Learning rate scheduling и early stopping — на ваше усмотрение.
        Можете добавлять классу __init__, методы и модули.
        """
        
        self.config = copy.deepcopy(config)

        self.architecture = config.get("architecture", "ffn")

        if self.architecture not in ("ffn", "cnn"):
            raise ValueError(
                
                f"Неизвестная архитектура: {self.architecture}"
    )

        seed = int(config.get("seed", 42))
        epochs = int(config.get("epochs", 10))
        batch_size = int(config.get("batch_size", 256))

        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs и batch_size должны быть положительными")

        torch.manual_seed(seed)
        torch.set_num_threads(int(config.get("torch_threads", 2)))

        self.device = torch.device(config.get("device", "cpu"))
        self.stft_config = STFTConfig(**config.get("stft", {}))

        if self.architecture == "ffn":
            self.network = FFN(
                n_features=self.stft_config.n_fft // 2 + 1,
                hidden_sizes=config.get("hidden_sizes", [256, 128]),
                dropout=float(config.get("dropout", 0.0)),
            )
        else:
            self.network = CNN(
            residual=bool(config.get("cnn_residual", False)),
            wide_context=bool(config.get("cnn_wide_context", False)),
            )

        self.network = self.network.to(self.device)

        train_dataset = TrainSpeechDataset(
            files=train_files,
            stft_config=self.stft_config,
            noise_config=config.get("noise", {}),
            snrs=config.get("train_snrs", [-5, 0, 5, 10, 15]),
            seed=seed,
        )

        val_dataset = ValidationSpeechDataset(
            manifest_path=config["val_pairs_manifest"],
            stft_config=self.stft_config,
        )

        max_val_pairs = config.get("max_val_pairs")
        if max_val_pairs is not None:
            limit = min(int(max_val_pairs), len(val_dataset))
            if limit < 1:
                raise ValueError("max_val_pairs должен быть положительным")
            val_dataset = Subset(val_dataset, range(limit))

        order_rng = torch.Generator().manual_seed(seed)

        train_loader = DataLoader(
            train_dataset,
            batch_size=None,
            shuffle=True,
            num_workers=0,
            generator=order_rng,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=None,
            shuffle=False,
            num_workers=0,
        )

        optimizer_name = str(config.get("optimizer", "adam")).lower()

        optimizers = {
            "adam": torch.optim.Adam,
            "sgd": torch.optim.SGD,
        }

        if optimizer_name not in optimizers:
            raise ValueError(f"Неизвестный оптимизатор: {optimizer_name}")

        optimizer = optimizers[optimizer_name](
            self.network.parameters(),
            lr=float(config.get("learning_rate", 0.001)),
            weight_decay=float(config.get("weight_decay", 0.0)),
        )
        loss_fn = nn.MSELoss()

        self.history = {
            "train_loss": [],
            "val_loss": [],
        }
        self.best_val_loss = float("inf")
        self.best_epoch = None
        best_state = None

        for epoch in range(epochs):
            self.network.train()
            train_error_sum = 0.0
            train_elements = 0

            for x, y in train_loader:
                if self.architecture == "ffn":
                    indices = torch.randperm(
                        len(x),
                        generator=order_rng,
                    )
                    batches = (
                        (
                            x[indices[start:start + batch_size]],
                            y[indices[start:start + batch_size]],
                        )
                        for start in range(0, len(x), batch_size)
                    )
                else:
                    batches = (
                        (
                            x.unsqueeze(0).unsqueeze(0),
                            y.unsqueeze(0).unsqueeze(0),
                        ),
                    )

                for x_batch, y_batch in batches:
                    x_batch = x_batch.to(self.device)
                    y_batch = y_batch.to(self.device)

                    optimizer.zero_grad()
                    prediction = self.network(x_batch)
                    loss = loss_fn(prediction, y_batch)

                    if not torch.isfinite(loss).item():
                        raise ValueError("Неконечный train loss")

                    loss.backward()
                    optimizer.step()

                    train_error_sum += loss.item() * y_batch.numel()
                    train_elements += y_batch.numel()

            train_loss = train_error_sum / train_elements

            self.network.eval()
            val_record_losses = []

            with torch.no_grad():
                for x, y in val_loader:
                    if self.architecture == "ffn":
                        batches = (
                            (
                                x[start:start + batch_size],
                                y[start:start + batch_size],
                            )
                            for start in range(0, len(x), batch_size)
                        )
                    else:
                        batches = (
                            (
                                x.unsqueeze(0).unsqueeze(0),
                                y.unsqueeze(0).unsqueeze(0),
                            ),
                        )

                    record_error_sum = 0.0
                    record_elements = 0

                    for x_batch, y_batch in batches:
                        x_batch = x_batch.to(self.device)
                        y_batch = y_batch.to(self.device)

                        prediction = self.network(x_batch)
                        loss = loss_fn(prediction, y_batch)

                        if not torch.isfinite(loss).item():
                            raise ValueError(
                                "Неконечный validation loss"
                            )

                        record_error_sum += (
                            loss.item() * y_batch.numel()
                        )
                        record_elements += y_batch.numel()

                    val_record_losses.append(
                        record_error_sum / record_elements
                    )
            val_loss = float(np.mean(val_record_losses))

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch + 1
                best_state = copy.deepcopy(self.network.state_dict())

            print(
                f"Epoch {epoch + 1}/{epochs}: "
                f"train_loss={train_loss:.6f}, "
                f"val_loss={val_loss:.6f}",
                flush=True,
            )

        self.network.load_state_dict(best_state)
        self.network.eval()

        print(
            f"Выбрана эпоха {self.best_epoch}, "
            f"val_loss={self.best_val_loss:.6f}"
        )

    def denoise(self, waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        """Один noisy float32 (N,) -> enhanced float32 (N,), finite, [-1,1].

        Вход не изменяйте. Каждая запись независима. Никакого обучения,
        доступа к clean, распознавания id или истории других WAV здесь нет.
        Разрешена обработка всего файла; потоковость не требуется.
        """
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Ожидается частота {SAMPLE_RATE} Hz")

        if not hasattr(self, "network"):
            raise RuntimeError("Сначала обучите или загрузите модель")

        audio = validate_audio(waveform).copy()

        spectrum = stft(
            torch.from_numpy(audio),
            self.stft_config,
        )
        features = torch.log1p(spectrum.abs())

        batch_size = int(self.config.get("batch_size", 256))
        predictions = []

        self.network.eval()

        with torch.inference_mode():
            if self.architecture == "cnn":
                network_input = (
                    features.unsqueeze(0)
                    .unsqueeze(0)
                    .to(self.device)
                )

                predicted_log_magnitude = (
                    self.network(network_input)[0, 0].cpu()
                )
            else:
                for start in range(0, len(features), batch_size):
                    batch = features[start:start + batch_size]
                    prediction = self.network(batch.to(self.device))
                    predictions.append(prediction.cpu())

                predicted_log_magnitude = torch.cat(
                    predictions,
                    dim=0,
                )

            predicted_magnitude = torch.expm1(
                predicted_log_magnitude
            )

            if not torch.isfinite(predicted_magnitude).all().item():
                raise ValueError("Неконечный предсказанный модуль спектра")

            enhanced_spectrum = torch.polar(
                predicted_magnitude,
                torch.angle(spectrum),
            )

            enhanced = istft(
                enhanced_spectrum,
                length=len(audio),
                config=self.stft_config,
            ).numpy()

        if not np.isfinite(enhanced).all():
            raise ValueError("Неконечные значения восстановленного сигнала")

        peak = float(np.max(np.abs(enhanced)))

        if peak > 1.0:
            enhanced = enhanced * (0.98 / peak)

        return enhanced.astype(np.float32, copy=False)

    def save(self, path: Path) -> None:
        """Сохраните веса, архитектуру, предобработку и все настройки в один файл.

        Рекомендуется словарь state_dict + простые метаданные, совместимый с
        torch.load(..., weights_only=True), но это необязательно. Не сохраняйте обучающие записи.
        """
        if not hasattr(self, "network"):
            raise RuntimeError("Нет обученной или загруженной модели")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        hidden_sizes = [
            layer.out_features
            for layer in self.network.network
            if isinstance(layer, nn.Linear)
        ][:-1]

        checkpoint = {
            "format_version": 1,
            "architecture": self.architecture,
            "representation": "log1p_magnitude",
            "sample_rate": SAMPLE_RATE,
            "hidden_sizes": hidden_sizes,
            "stft": self.stft_config.to_dict(),
            "state_dict": {
                name: tensor.detach().cpu()
                for name, tensor in self.network.state_dict().items()
            },
            "config": copy.deepcopy(self.config),
            "history": copy.deepcopy(self.history),
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
        }

        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: Path) -> "Model":
        """Восстановите готовую к denoise модель без повторного fit."""
        checkpoint = torch.load(
            Path(path),
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint["format_version"] != 1:
            raise ValueError("Неподдерживаемая версия checkpoint")

        architecture = checkpoint["architecture"]

        if architecture not in ("ffn", "cnn"):
            raise ValueError(
        f"Неизвестная архитектура: {architecture}"
         )
        if checkpoint["representation"] != "log1p_magnitude":
            raise ValueError("Неизвестное представление аудио")

        if checkpoint["sample_rate"] != SAMPLE_RATE:
            raise ValueError("Несовместимая частота дискретизации")

        instance = cls()

        instance.config = copy.deepcopy(checkpoint["config"])
        instance.device = torch.device("cpu")
        instance.stft_config = STFTConfig(**checkpoint["stft"])

        instance.architecture = architecture
        if architecture == "ffn":
            instance.network = FFN(
        n_features=instance.stft_config.n_fft // 2 + 1,
        hidden_sizes=checkpoint["hidden_sizes"],
    )
        else:
            instance.network = CNN(
            residual=bool(instance.config.get("cnn_residual", False)),
            wide_context=bool(
                instance.config.get("cnn_wide_context", False)
                ),
            )

        instance.network = instance.network.to(instance.device)

        instance.network.load_state_dict(checkpoint["state_dict"])
        instance.network.eval()

        instance.history = copy.deepcopy(checkpoint["history"])
        instance.best_epoch = checkpoint["best_epoch"]
        instance.best_val_loss = checkpoint["best_val_loss"]

        return instance