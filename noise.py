from pathlib import Path
import numpy as np

from denoise_lab import SAMPLE_RATE, read_audio

class NoiseGenerator:
    def __init__(self, config: dict | None = None):
        self.config = dict(config or {})
        self.families = list(
            self.config.get("families", ["white"])
        )
        allowed = {"white", "hum", "impulse", "metro"}

        if not self.families:
            raise ValueError("Список семейств шумов пуст")

        if not set(self.families).issubset(allowed):
            raise ValueError("Неизвестное семейство шума")

        if len(set(self.families)) != len(self.families):
            raise ValueError("Семейства не должны повторяться")

        self.metro_recordings = []
        self.last_metadata = {}

        if "metro" in self.families:
            metro_dir = self.config.get("metro_dir")

            if metro_dir is None:
                raise ValueError("Для метро укажите metro_dir")

            paths = sorted(Path(metro_dir).glob("*.wav"))

            if not paths:
                raise FileNotFoundError(
                    f"Нет WAV-файлов в {metro_dir}"
                )

            self.metro_recordings = [
                (path, read_audio(path))
                for path in paths
            ]


    def generate(self, num_samples: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
        """Верните finite float32 (num_samples,) с ненулевой мощностью.

        Используйте переданный rng для всех случайных решений. Один seed
        должен воспроизводить результат. Амплитуду под заданный SNR задаёт
        denoise_lab.mixing.mix_at_snr, поэтому здесь достаточно любого
        конечного ненулевого масштаба. Можно добавлять параметры и методы.
        """
        if num_samples <= 0:
            raise ValueError("num_samples должен быть положительным")

        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Ожидается {SAMPLE_RATE} Hz")

        if len(self.families) == 1:
            family = self.families[0]
        else:
            family = str(rng.choice(self.families))

        self.last_metadata = {"family": family}

        if family == "white":
            noise = rng.normal(size=num_samples)

        elif family == "hum":
            noise = self._hum(num_samples, sample_rate, rng)

        elif family == "impulse":
            noise = self._impulse(num_samples, sample_rate, rng)

        else:
            noise = self._metro(num_samples, rng)

        noise = np.asarray(noise, dtype=np.float32)

        if noise.shape != (num_samples,):
            raise ValueError("Неверная форма шума")

        if not np.isfinite(noise).all():
            raise ValueError("Шум содержит NaN или Inf")

        if not np.any(noise):
            raise ValueError("Получился нулевой шум")

        return noise

    def _hum(self, num_samples, sample_rate, rng):
        time = np.arange(num_samples) / sample_rate

        base_frequency = rng.uniform(45.0, 65.0)
        harmonics = int(rng.integers(2, 6))

        noise = np.zeros(num_samples, dtype=np.float64)

        for harmonic in range(1, harmonics + 1):
            phase = rng.uniform(0.0, 2 * np.pi)
            amplitude = rng.uniform(0.5, 1.0) / harmonic

            noise += amplitude * np.sin(
                2 * np.pi * base_frequency * harmonic * time
                + phase
            )

        modulation_frequency = rng.uniform(0.2, 1.0)
        modulation_phase = rng.uniform(0.0, 2 * np.pi)

        envelope = 1.0 + 0.3 * np.sin(
            2 * np.pi * modulation_frequency * time
            + modulation_phase
        )

        return noise * envelope

    def _impulse(self, num_samples, sample_rate, rng):
        duration_s = num_samples / sample_rate
        rate = rng.uniform(2.0, 8.0)
        count = max(1, int(rng.poisson(rate * duration_s)))

        noise = 0.001 * rng.normal(size=num_samples)

        for _ in range(count):
            start = int(rng.integers(0, num_samples))
            duration_ms = rng.uniform(0.5, 3.0)

            length = max(
                1,
                int(duration_ms * sample_rate / 1000),
            )
            length = min(length, num_samples - start)

            envelope = np.hanning(length + 2)[1:-1]
            pulse = rng.normal(size=length) * envelope
            amplitude = rng.uniform(0.5, 2.0)

            noise[start:start + length] += amplitude * pulse

        return noise

    def _metro(self, num_samples, rng):
        eligible = [
            (path, audio)
            for path, audio in self.metro_recordings
            if len(audio) >= num_samples
        ]

        if not eligible:
            raise ValueError(
                "Нет участка метро достаточной длины. "
                "Повторение и склеивание отключены."
            )

        index = int(rng.integers(0, len(eligible)))
        path, audio = eligible[index]

        start = int(
            rng.integers(0, len(audio) - num_samples + 1)
        )

        self.last_metadata.update({
            "source_file": str(path),
            "start_sample": start,
            "num_samples": num_samples,
        })

        return audio[start:start + num_samples].copy()
