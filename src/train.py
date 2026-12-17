"""PyTorch transfer-learning trainer and ONNX exporter for TruckTime plate classification."""

from __future__ import annotations

import argparse
import copy
import importlib
import inspect
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from src.dataset import (
    NONE_CLASS,
    DatasetSample,
    calibrate_threshold,
    parse_dataset_dir,
    split_by_sessions,
)
from src.model_io import (
    DEFAULT_MEAN,
    DEFAULT_STD,
    ModelMetadata,
    apply_roi,
    save_metadata,
    validate_roi,
)

SUPPORTED_ARCHITECTURES = ("mobilenet_v3_large", "mobilenet_v3_small", "resnet18")


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for a local CPU or Colab GPU training run."""

    data_dir: Path
    output_dir: Path = Path("models")
    architecture: str = "mobilenet_v3_large"
    input_width: int = 1280
    input_height: int = 720
    roi: tuple[float, float, float, float] | None = None
    include_plates: tuple[str, ...] | None = None
    phase1_epochs: int = 5
    phase2_epochs: int = 18
    batch_size: int = 16
    grad_accum_steps: int = 1
    phase1_lr: float = 1e-3
    phase2_lr: float = 1e-4
    val_ratio: float = 0.2
    session_gap_minutes: int = 30
    patience: int = 5
    seed: int = 42
    pretrained: bool = True
    num_workers: int = 0


def _import_training_deps() -> tuple[Any, Any, Any, Any, Any, Any]:
    """Import optional training dependencies with a clear installation hint."""
    try:
        torch = importlib.import_module("torch")
        nn = importlib.import_module("torch.nn")
        data_mod = importlib.import_module("torch.utils.data")
        tv_models = importlib.import_module("torchvision.models")
        tv_transforms = importlib.import_module("torchvision.transforms")
        sk_metrics = importlib.import_module("sklearn.metrics")
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are not installed. "
            "Install them with: uv sync --extra train (or pip install -e '.[train]')"
        ) from exc
    return torch, nn, data_mod, tv_models, tv_transforms, sk_metrics


def _build_backbone(
    tv_models: Any,
    nn: Any,
    architecture: str,
    num_classes: int,
    pretrained: bool,
) -> tuple[Any, list[Any]]:
    """Construct a torchvision backbone and return `(model, classifier_params)`."""
    if architecture == "mobilenet_v3_large":
        weights = tv_models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = tv_models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model, list(model.classifier.parameters())

    if architecture == "mobilenet_v3_small":
        weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = tv_models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model, list(model.classifier.parameters())

    if architecture == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model, list(model.fc.parameters())

    raise ValueError(
        f"Unsupported architecture {architecture!r}; expected one of {SUPPORTED_ARCHITECTURES}"
    )


def _make_torch_dataset(
    torch: Any,
    data_mod: Any,
    tv_transforms: Any,
    samples: Sequence[DatasetSample],
    class_to_idx: dict[str, int],
    width: int,
    height: int,
    roi: tuple[float, float, float, float] | None,
    augment: bool,
) -> Any:
    """Create a streaming PyTorch Dataset that crops ROI on native 4K before resizing."""
    ops: list[Any] = [tv_transforms.ToPILImage()]
    if augment:
        ops.extend(
            [
                tv_transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.2),
                tv_transforms.RandomAffine(
                    degrees=3.0,
                    translate=(0.05, 0.05),
                    scale=(0.92, 1.08),
                ),
            ]
        )
    ops.extend(
        [
            tv_transforms.ToTensor(),
            tv_transforms.Normalize(mean=list(DEFAULT_MEAN), std=list(DEFAULT_STD)),
        ]
    )
    transform = tv_transforms.Compose(ops)

    class _PlateImageDataset(data_mod.Dataset):
        def __len__(self) -> int:
            return len(samples)

        def __getitem__(self, idx: int) -> tuple[Any, int]:
            sample = samples[idx]
            bgr = cv2.imread(str(sample.path), cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                raise RuntimeError(f"Failed to read image: {sample.path}")
            cropped = apply_roi(bgr, roi)
            resized = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            tensor = transform(rgb)
            return tensor, class_to_idx[sample.label]

    return _PlateImageDataset()


def _evaluate_model(
    torch: Any,
    model: Any,
    loader: Any,
    device: Any,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Run validation inference and return `(probabilities, y_true)` numpy arrays."""
    model.eval()
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(inputs)
                probs = torch.softmax(logits.float(), dim=1)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(targets.numpy())
    if not all_probs:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.concatenate(all_probs, axis=0), np.concatenate(all_targets, axis=0)


def _train_epoch(
    torch: Any,
    model: Any,
    loader: Any,
    criterion: Any,
    optimizer: Any,
    scaler: Any,
    device: Any,
    use_amp: bool,
    grad_accum_steps: int,
) -> float:
    """Run a single training epoch with optional AMP and gradient accumulation."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    total_samples = 0

    for step, (inputs, targets) in enumerate(loader, start=1):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(inputs)
            loss = criterion(logits, targets) / float(grad_accum_steps)

        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        running_loss += float(loss.item()) * grad_accum_steps * int(targets.size(0))
        total_samples += int(targets.size(0))

        if step % grad_accum_steps == 0 or step == len(loader):
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    return running_loss / max(1, total_samples)


def _export_to_onnx(
    torch: Any,
    model_cpu: Any,
    dummy_input: Any,
    onnx_path: Path,
) -> None:
    """Export PyTorch model to a single-file opset-17 ONNX graph (PyTorch >= 2.9 safe)."""
    export_kwargs: dict[str, Any] = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch"}, "logits": {0: "batch"}},
        "opset_version": 17,
    }
    try:
        params = inspect.signature(torch.onnx.export).parameters
    except (TypeError, ValueError):
        params = {}
    if "dynamo" in params:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model_cpu, dummy_input, str(onnx_path), **export_kwargs)


def _verify_onnx_parity(
    torch: Any,
    model: Any,
    onnx_path: Path,
    height: int,
    width: int,
) -> None:
    """Verify exported ONNX logits match PyTorch CPU logits on a random sample tensor."""
    model.eval()
    sample = torch.randn(1, 3, height, width, dtype=torch.float32)
    with torch.no_grad():
        torch_logits = model(sample).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_logits = np.asarray(session.run(None, {input_name: sample.numpy()})[0], dtype=np.float32)
    if not np.allclose(torch_logits, ort_logits, atol=1e-3, rtol=1e-3):
        max_diff = float(np.max(np.abs(torch_logits - ort_logits)))
        raise RuntimeError(f"ONNX parity check failed: max abs diff = {max_diff:.6f}")


def train_and_export(config: TrainConfig) -> ModelMetadata:
    """Train a 2-phase CNN plate classifier, calibrate threshold, and export ONNX + JSON."""
    if config.grad_accum_steps <= 0:
        raise ValueError("grad_accum_steps must be >= 1")
    if config.input_width <= 0 or config.input_height <= 0:
        raise ValueError("input_width and input_height must be > 0")
    validate_roi(config.roi)

    torch, nn, data_mod, tv_models, tv_transforms, sk_metrics = _import_training_deps()

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    samples = parse_dataset_dir(config.data_dir, include_plates=config.include_plates)
    if not samples:
        raise ValueError(f"No valid labeled images found in {config.data_dir}")

    labels = sorted({sample.label for sample in samples})
    if NONE_CLASS not in labels:
        raise ValueError(
            f"Dataset must include negative ('{NONE_CLASS}') images without a plate suffix."
        )
    classes = tuple([NONE_CLASS, *(label for label in labels if label != NONE_CLASS)])
    if len(classes) < 2:
        raise ValueError("Dataset must contain at least one plate class in addition to NONE.")
    class_to_idx = {label: idx for idx, label in enumerate(classes)}

    train_samples, val_samples = split_by_sessions(
        samples,
        val_ratio=config.val_ratio,
        session_gap_minutes=config.session_gap_minutes,
        seed=config.seed,
    )
    if not train_samples or not val_samples:
        raise ValueError("Dataset is too small to produce non-empty train and validation splits.")

    print(
        f"Loaded {len(samples)} images across {len(classes)} classes "
        f"(train={len(train_samples)}, val={len(val_samples)})."
    )
    print("Train distribution:", dict(sorted(Counter(s.label for s in train_samples).items())))
    print("Val distribution:  ", dict(sorted(Counter(s.label for s in val_samples).items())))

    train_ds = _make_torch_dataset(
        torch,
        data_mod,
        tv_transforms,
        train_samples,
        class_to_idx,
        config.input_width,
        config.input_height,
        config.roi,
        augment=True,
    )
    val_ds = _make_torch_dataset(
        torch,
        data_mod,
        tv_transforms,
        val_samples,
        class_to_idx,
        config.input_width,
        config.input_height,
        config.roi,
        augment=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Training device: {device} (AMP={'on' if use_amp else 'off'})")

    train_loader = data_mod.DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=use_amp,
    )
    val_loader = data_mod.DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=use_amp,
    )

    model, head_params = _build_backbone(
        tv_models,
        nn,
        architecture=config.architecture,
        num_classes=len(classes),
        pretrained=config.pretrained,
    )
    model = model.to(device)

    counts = Counter(s.label for s in train_samples)
    total = float(len(train_samples))
    weights = torch.tensor(
        [total / (len(classes) * max(1, counts[label])) for label in classes],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())

    # Phase 1: freeze backbone, train classification head
    for param in model.parameters():
        param.requires_grad = False
    for param in head_params:
        param.requires_grad = True

    opt_p1 = torch.optim.AdamW(head_params, lr=config.phase1_lr, weight_decay=1e-4)
    for epoch in range(1, config.phase1_epochs + 1):
        loss = _train_epoch(
            torch,
            model,
            train_loader,
            criterion,
            opt_p1,
            scaler,
            device,
            use_amp,
            config.grad_accum_steps,
        )
        probs, y_true = _evaluate_model(torch, model, val_loader, device, use_amp)
        y_pred = np.argmax(probs, axis=1)
        val_f1 = float(sk_metrics.f1_score(y_true, y_pred, average="macro", zero_division=0))
        val_acc = float(sk_metrics.accuracy_score(y_true, y_pred))
        print(
            f"[Phase 1 | Epoch {epoch}/{config.phase1_epochs}] "
            f"loss={loss:.4f} acc={val_acc:.4f} macro_f1={val_f1:.4f}"
        )
        if val_f1 >= best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())

    # Phase 2: unfreeze full network with low learning rate + early stopping
    for param in model.parameters():
        param.requires_grad = True

    opt_p2 = torch.optim.AdamW(model.parameters(), lr=config.phase2_lr, weight_decay=1e-4)
    epochs_no_improve = 0
    for epoch in range(1, config.phase2_epochs + 1):
        loss = _train_epoch(
            torch,
            model,
            train_loader,
            criterion,
            opt_p2,
            scaler,
            device,
            use_amp,
            config.grad_accum_steps,
        )
        probs, y_true = _evaluate_model(torch, model, val_loader, device, use_amp)
        y_pred = np.argmax(probs, axis=1)
        val_f1 = float(sk_metrics.f1_score(y_true, y_pred, average="macro", zero_division=0))
        val_acc = float(sk_metrics.accuracy_score(y_true, y_pred))
        print(
            f"[Phase 2 | Epoch {epoch}/{config.phase2_epochs}] "
            f"loss={loss:.4f} acc={val_acc:.4f} macro_f1={val_f1:.4f}"
        )
        if val_f1 > best_f1 + 1e-4:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.patience:
                print(f"Early stopping at Phase 2 epoch {epoch} (best macro_f1={best_f1:.4f}).")
                break

    model.load_state_dict(best_state)
    final_probs, final_y_true = _evaluate_model(torch, model, val_loader, device, use_amp)
    none_index = class_to_idx[NONE_CLASS]
    recommended_threshold = calibrate_threshold(final_probs, final_y_true, none_index=none_index)

    raw_preds = np.argmax(final_probs, axis=1)
    max_probs = np.max(final_probs, axis=1)
    final_preds = np.where(
        (raw_preds != none_index) & (max_probs < recommended_threshold),
        none_index,
        raw_preds,
    )
    final_acc = float(sk_metrics.accuracy_score(final_y_true, final_preds))
    final_macro_f1 = float(
        sk_metrics.f1_score(final_y_true, final_preds, average="macro", zero_division=0)
    )

    print(f"\nCalibrated threshold: {recommended_threshold:.2f}")
    print(f"Final validation accuracy: {final_acc:.4f} | macro-F1: {final_macro_f1:.4f}")
    print(
        sk_metrics.classification_report(
            final_y_true,
            final_preds,
            labels=list(range(len(classes))),
            target_names=list(classes),
            zero_division=0,
        )
    )
    print("Confusion matrix (rows=true, cols=pred):")
    print(
        sk_metrics.confusion_matrix(
            final_y_true,
            final_preds,
            labels=list(range(len(classes))),
        )
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = config.output_dir / "plate_classifier.onnx"
    meta_path = config.output_dir / "plate_classifier.json"

    model_cpu = model.to("cpu").eval()
    dummy_input = torch.randn(1, 3, config.input_height, config.input_width, dtype=torch.float32)
    _export_to_onnx(torch, model_cpu, dummy_input, onnx_path)
    _verify_onnx_parity(torch, model_cpu, onnx_path, config.input_height, config.input_width)

    metadata = ModelMetadata(
        schema_version=1,
        architecture=config.architecture,
        classes=classes,
        none_class=NONE_CLASS,
        input_width=config.input_width,
        input_height=config.input_height,
        roi=config.roi,
        mean=DEFAULT_MEAN,
        std=DEFAULT_STD,
        recommended_threshold=recommended_threshold,
        trained_at=datetime.now().isoformat(timespec="seconds"),
        metrics={
            "val_accuracy": round(final_acc, 4),
            "val_macro_f1": round(final_macro_f1, 4),
        },
    )
    save_metadata(metadata, meta_path)
    print(f"\nExported verified model bundle:\n  - {onnx_path}\n  - {meta_path}")
    return metadata


def _parse_roi_arg(raw: str | None) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI must be 4 comma-separated floats: x1,y1,x2,y2")
    roi = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
    validate_roi(roi)
    return roi


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for `trucktime-train` / `python -m src.train`."""
    parser = argparse.ArgumentParser(
        description="Train and export a custom ONNX license plate classifier for TruckTime."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Flat folder of labeled images",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="Destination folder for plate_classifier.onnx and plate_classifier.json",
    )
    parser.add_argument(
        "--arch",
        choices=SUPPORTED_ARCHITECTURES,
        default="mobilenet_v3_large",
        help="Torchvision backbone architecture",
    )
    parser.add_argument("--width", type=int, default=1280, help="Model input width in pixels")
    parser.add_argument("--height", type=int, default=720, help="Model input height in pixels")
    parser.add_argument(
        "--roi",
        type=str,
        default=None,
        help="Optional normalized ROI x1,y1,x2,y2 cropped before resize (e.g. 0.1,0.3,0.9,0.9)",
    )
    parser.add_argument(
        "--plates",
        type=str,
        default=None,
        help="Optional comma-separated whitelist of plates to include (omits other plate images)",
    )
    parser.add_argument("--phase1-epochs", type=int, default=5, help="Frozen-backbone epochs")
    parser.add_argument("--phase2-epochs", type=int, default=18, help="Fine-tuning epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps for high resolutions on limited VRAM",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument(
        "--session-gap-minutes",
        type=int,
        default=30,
        help="Gap in minutes separating temporal sessions per class",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet pretrained weights (useful for offline smoke tests)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for training and exporting the TruckTime ONNX classifier."""
    args = build_arg_parser().parse_args(argv)
    include_plates = (
        tuple(p.strip().upper() for p in args.plates.split(",") if p.strip())
        if args.plates
        else None
    )
    config = TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        architecture=args.arch,
        input_width=args.width,
        input_height=args.height,
        roi=_parse_roi_arg(args.roi),
        include_plates=include_plates,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        val_ratio=args.val_ratio,
        session_gap_minutes=args.session_gap_minutes,
        pretrained=not args.no_pretrained,
    )
    train_and_export(config)


if __name__ == "__main__":
    main()
