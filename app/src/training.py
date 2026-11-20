"""Treinamento SafeBox com métricas locais, checkpoint e teste de retomada.

Exemplos (a partir da raiz):
  local/venv/bin/python -m app.src.training --dry-run
  local/venv/bin/python -m app.src.training --smoke --stop-after-epochs 1
  local/venv/bin/python -m app.src.training --smoke --resume outputs/training/yolo26m-v3-smoke/weights/last.pt
  local/venv/bin/python -m app.src.training
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import shutil
import time
from collections import Counter
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import yaml

from app.src.runtime import ROOT, runtime_settings

NAMES = {0: "person", 1: "helmet", 2: "vest", 3: "mask", 4: "goggles"}
DEFAULT_CONFIG = ROOT / "configs/train-yolo26m-v3.yaml"


class PlannedPause(Exception):
    """Interrupção deliberada após gravar um checkpoint retomável."""


def absolute(path: str | Path) -> Path:
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def dataset_check(path: Path) -> dict:
    """Confere somente treino/validação; não abre o conjunto de teste."""
    config = yaml.safe_load(path.read_text())
    names = {int(k): v for k, v in config["names"].items()}
    if names != NAMES or config.get("nc", 5) != 5:
        raise ValueError("O dataset deve conter as cinco classes SafeBox na ordem combinada.")
    root = absolute(config["path"])
    result = {}
    identifiers = set()
    for split in ("train", "val"):
        folder = root / config[split]
        if folder.name != "images" or not folder.is_dir():
            raise ValueError(f"Diretório de imagens inválido: {folder}")
        images = {p.stem: p for p in folder.iterdir() if p.is_file()}
        labels = {p.stem: p for p in folder.with_name("labels").glob("*.txt")}
        if not images or set(images) != set(labels):
            raise ValueError(f"Correspondência imagem/label inválida em {split}.")
        if identifiers & set(images):
            raise ValueError("Uma imagem aparece tanto no treino quanto na validação.")
        identifiers.update(images)
        counts = Counter()
        for label in labels.values():
            counts.update(int(row.split()[0]) for row in label.read_text().splitlines())
        if set(counts) != set(NAMES):
            raise ValueError(f"Faltam classes no conjunto {split}: {set(NAMES) - set(counts)}")
        result[split] = {"images": len(images), "boxes": {NAMES[i]: counts[i] for i in NAMES}}
    return result


def select_smoke_rows(
    records: list[dict], split: str, count: int, seed: int, dataset_root: Path
) -> list[dict]:
    """Amostra determinística por split, com classes, fontes e cena densa."""
    pool = [r for r in records if r["split"] == split]
    if split not in {"train", "val"} or count < 5 or count > len(pool):
        raise ValueError("Amostra curta inválida; apenas treino e validação são permitidos.")
    rng = random.Random(seed)
    rng.shuffle(pool)
    selected = {}
    classes = {}
    for row in pool:
        label = dataset_root / row["split_label"]
        classes[row["id"]] = [int(line.split()[0]) for line in label.read_text().splitlines()]
    dense = max(pool, key=lambda r: len(classes[r["id"]]))
    selected[dense["id"]] = dense
    for c in (3, 4, 2, 1, 0):
        for row in [r for r in pool if c in classes[r["id"]]][:4]:
            selected.setdefault(row["id"], row)
    def source_name(row):
        return row.get("source_dataset", row.get("source"))

    for source in sorted({source_name(r) for r in pool}):
        row = next(r for r in pool if source_name(r) == source)
        selected.setdefault(row["id"], row)
    for row in pool:
        if len(selected) >= count:
            break
        selected.setdefault(row["id"], row)
    # Small custom counts may not fit all source/class representatives.
    chosen = list(selected.values())[:count]
    if {c for r in chosen for c in classes[r["id"]]} != set(NAMES):
        raise ValueError("A amostra deve conter as cinco classes; aumente seu tamanho.")
    return sorted(chosen, key=lambda r: r["id"])


def smoke_dataset(config: dict) -> Path:
    manifest_path = absolute(config["split_manifest"])
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "completed":
        raise ValueError("A divisão deve estar concluída antes do teste curto.")
    data_config = yaml.safe_load(absolute(config["data"]).read_text())
    dataset_root = absolute(data_config["path"])
    if absolute(manifest["dataset"]) != dataset_root:
        raise ValueError("Manifesto e configuração apontam para divisões diferentes.")
    folder = absolute(config["smoke"]["dataset_dir"])
    selected = []
    for split in ("train", "val"):
        selected += select_smoke_rows(
            manifest["records"],
            split,
            config["smoke"][f"{split}_images"],
            config["training"]["seed"],
            dataset_root,
        )
    sample = {
        "split_manifest_sha256": sha(manifest_path),
        "dataset_root": str(dataset_root),
        "records": selected,
    }
    receipt = folder / "selection.json"
    if receipt.exists() and json.loads(receipt.read_text()) != sample:
        raise ValueError("A amostra curta existente difere desta configuração; use outra pasta.")
    for row in selected:
        for kind in ("image", "label"):
            source = dataset_root / row[f"split_{kind}"]
            dest = folder / row[f"split_{kind}"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if sha(source) != row[f"{kind}_sha256"]:
                raise ValueError(f"Conteúdo mudou desde a divisão: {source}")
            if not dest.exists():
                shutil.copy2(source, dest)
            if sha(dest) != row[f"{kind}_sha256"]:
                raise ValueError(f"Cópia curta divergente: {dest}")
    save_json(receipt, sample)
    path = folder / "dataset.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "path": str(folder),
                "train": "train/images",
                "val": "val/images",
                "nc": 5,
                "names": NAMES,
            },
            sort_keys=False,
        )
    )
    return path


def resume_start_epoch(checkpoint: dict) -> int:
    """Reject stripped/completed weights before treating them as resumable state."""
    if checkpoint.get("epoch", -1) < 0 or checkpoint.get("optimizer") is None:
        raise ValueError(
            "Checkpoint finalizado/sem otimizador; use last.pt de um treino interrompido."
        )
    start = checkpoint["epoch"] + 1
    if start >= checkpoint["train_args"]["epochs"]:
        raise ValueError("O checkpoint já atingiu o limite de épocas.")
    return start


def verify_initial_weights(config: dict) -> tuple[Path, str]:
    """Verify initial weights before loading any model or checkpoint."""
    weights = absolute(config["model"])
    if not weights.is_file():
        raise FileNotFoundError(f"Pesos pré-treinados não encontrados: {weights}")
    digest = sha(weights)
    expected = config.get("initial_weights_sha256")
    if config.get("fresh_start_only") and not expected:
        raise ValueError("Configuração de início novo deve fixar o hash oficial dos pesos.")
    if expected is not None and expected != digest:
        raise ValueError("Hash dos pesos iniciais difere dos pesos oficiais fixados no YAML.")
    return weights, digest


def verify_resume_policy(config: dict, args: argparse.Namespace, weights_hash: str) -> None:
    """V3 complete runs always start fresh; only their own smoke may resume."""
    if not args.resume or not config.get("fresh_start_only"):
        return
    smoke_dir = absolute(config["project"]) / config["smoke"]["name"]
    expected = smoke_dir / "weights/last.pt"
    if not args.smoke or absolute(args.resume) != expected:
        raise ValueError("A v3 completa exige pesos oficiais, sem resume. Apenas o smoke v3 pode retomar seu próprio last.pt.")
    status = json.loads((smoke_dir / "run-status.json").read_text())
    if status["pretrained_sha256"] != weights_hash:
        raise ValueError("O smoke não foi iniciado com os pesos oficiais esperados.")
    if Path(status["dataset"]) != absolute(config["smoke"]["dataset_dir"]) / "dataset.yaml":
        raise ValueError("O checkpoint não pertence ao dataset do smoke desta versão.")


def run_training(args: argparse.Namespace) -> None:
    config_path = absolute(args.config)
    config = yaml.safe_load(config_path.read_text())
    weights, weights_hash = verify_initial_weights(config)
    verify_resume_policy(config, args, weights_hash)
    data_path = absolute(config["data"])
    if args.smoke:
        data_path = smoke_dataset(config)
    checked = dataset_check(data_path)
    parameters = dict(config["training"])
    if args.smoke:
        parameters.update(
            {
                k: v
                for k, v in config["smoke"].items()
                if k not in {"name", "train_images", "val_images", "dataset_dir"}
            }
        )
    if args.batch is not None:
        parameters["batch"] = args.batch
    if args.device is not None:
        parameters["device"] = args.device
    name = args.name or (config["smoke"]["name"] if args.smoke else config["name"])
    save_dir = absolute(config["project"]) / name
    if args.stop_after_epochs and not args.smoke:
        raise ValueError("A pausa planejada é permitida apenas no teste curto (--smoke).")
    if args.stop_after_epochs is not None and not 0 < args.stop_after_epochs < parameters["epochs"]:
        raise ValueError("A pausa deve ocorrer após uma época positiva e antes da última época.")
    if args.dry_run:
        dry_model = weights
        dry_resume = None
        if args.resume:
            runtime_settings()
            import torch

            dry_model = absolute(args.resume)
            checkpoint = torch.load(dry_model, map_location="cpu", weights_only=False)
            dry_resume = resume_start_epoch(checkpoint)
            data_path = Path(checkpoint["train_args"]["data"])
            checked = dataset_check(data_path)
            parameters = checkpoint["train_args"].copy()
            save_dir = dry_model.parent.parent
            for key in ("device", "batch"):
                if getattr(args, key) is not None:
                    parameters[key] = getattr(args, key)
            del checkpoint
        print(
            json.dumps(
                {
                    "model": str(dry_model),
                    "initial_weights_sha256": weights_hash,
                    "fresh_start_only": config.get("fresh_start_only", False),
                    "resume_start_epoch_zero_based": dry_resume,
                    "data": str(data_path),
                    "datasets": checked,
                    "save_dir": str(save_dir),
                    "training": parameters,
                },
                indent=2,
            )
        )
        return
    runtime_settings()
    import torch
    from ultralytics import YOLO, settings
    from ultralytics.utils import LOGGER

    # Only local metrics; no remote experiment trackers or artifact upload.
    settings.update(
        {
            "weights_dir": str(ROOT / "models/local/pretrained"),
            "runs_dir": str(absolute(config["project"])),
            "sync": False,
            **{
                k: False
                for k in (
                    "wandb",
                    "comet",
                    "clearml",
                    "mlflow",
                    "raytune",
                    "dvc",
                    "tensorboard",
                )
            },
        }
    )
    device = str(parameters["device"])
    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA indisponível: execute com acesso à GPU; não haverá fallback para CPU."
        )
    torch.set_num_threads(4)
    resumed = None
    if args.resume:
        resumed = absolute(args.resume)
        if not resumed.is_file():
            raise FileNotFoundError(resumed)
        checkpoint = torch.load(resumed, map_location="cpu", weights_only=False)
        resume_start_epoch(checkpoint)
        data_path = Path(checkpoint["train_args"]["data"])
        checked = dataset_check(data_path)
        save_dir = resumed.parent.parent
        model = YOLO(str(resumed))
        train_kwargs = {
            "resume": True,
            "data": str(data_path),
            "device": parameters["device"],
            "save_dir": str(save_dir),
        }
        if args.batch is not None:
            train_kwargs["batch"] = args.batch
        del checkpoint
    else:
        if save_dir.exists():
            raise FileExistsError(f"Execução já existe: {save_dir}. Use --resume ou outro --name.")
        model = YOLO(str(weights))
        train_kwargs = dict(
            **parameters,
            data=str(data_path),
            project=str(save_dir.parent),
            name=save_dir.name,
            # Existing runs are refused above; this directory is reserved for
            # our logger, so Ultralytics must not increment the chosen name.
            exist_ok=True,
        )
    save_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(save_dir / "run.log")
    LOGGER.addHandler(handler)
    writer = None
    if config.get("tensorboard"):
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(save_dir / "tensorboard"))
    state = {
        "status": "starting",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "config": str(config_path),
        "config_sha256": sha(config_path),
        "entrypoint_sha256": sha(Path(__file__)),
        "pretrained_weights": str(weights),
        "pretrained_sha256": weights_hash,
        "dataset": str(data_path),
        "dataset_yaml_sha256": sha(data_path),
        "datasets": checked,
        "resumed_from": str(resumed) if resumed else None,
        "packages": {p: metadata.version(p) for p in ("torch", "torchvision", "ultralytics")},
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if device != "cpu":
        props = torch.cuda.get_device_properties(int(device))
        state.update(gpu=props.name, gpu_total_gib=props.total_memory / 2**30)
    attempt_path = save_dir / f"attempt-{time.time_ns()}.json"
    save_json(attempt_path, state)
    epoch_started = -1
    started_at = 0.0

    def on_start(trainer):
        if Path(trainer.save_dir).resolve() != save_dir.resolve():
            raise RuntimeError("Logs e checkpoints devem usar o mesmo diretório da execução.")
        state.update(
            status="running",
            actual_batch=int(trainer.batch_size),
            start_epoch=int(trainer.start_epoch),
            total_epochs=int(trainer.epochs),
            train_images=len(trainer.train_loader.dataset),
            val_images=len(trainer.test_loader.dataset),
            optimizer=type(trainer.optimizer).__name__,
        )
        save_json(attempt_path, state)

    def on_epoch_start(trainer):
        nonlocal epoch_started, started_at
        epoch_started = trainer.epoch
        started_at = time.monotonic()
        if trainer.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(trainer.device)

    def on_epoch_end(trainer):
        final = trainer.epoch != epoch_started
        event = {
            "stage": "best_checkpoint_validation" if final else "epoch",
            "epoch": int(epoch_started + 1),
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "metrics": {k: float(v) for k, v in trainer.metrics.items()},
        }
        if not final:
            event.update(
                loss={
                    k: float(v)
                    for k, v in trainer.label_loss_items(trainer.tloss, prefix="train").items()
                },
                seconds=time.monotonic() - started_at,
                batch=int(trainer.batch_size),
                best_fitness=float(trainer.best_fitness),
            )
        metrics = trainer.validator.metrics
        by_class = {name: None for name in NAMES.values()}
        for index, cls in enumerate(metrics.ap_class_index):
            p, r, ap50, ap = metrics.class_result(index)
            by_class[NAMES[int(cls)]] = {
                "precision": float(p),
                "recall": float(r),
                "map50": float(ap50),
                "map50_95": float(ap),
            }
        event["validation_by_class"] = by_class
        if trainer.device.type == "cuda":
            event.update(
                gpu_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                gpu_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            )
        with (save_dir / "epoch-metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        save_json(save_dir / "latest-metrics.json", event)
        if writer:
            prefix = "best_validation/" if final else ""
            for key, value in {**event.get("loss", {}), **event["metrics"]}.items():
                writer.add_scalar(prefix + key, value, event["epoch"])
            for name, values in by_class.items():
                for key, value in (values or {}).items():
                    writer.add_scalar(f"{prefix}class/{name}/{key}", value, event["epoch"])
            writer.flush()
        if not final and args.stop_after_epochs and trainer.epoch + 1 >= args.stop_after_epochs:
            raw = torch.load(trainer.last, map_location="cpu", weights_only=False)
            if raw.get("optimizer") is None or raw.get("epoch") != trainer.epoch:
                raise RuntimeError("A pausa exige checkpoint com época e otimizador preservados.")
            raise PlannedPause(
                "Checkpoint e métricas salvos; pausa deliberada para testar retomada."
            )

    model.add_callback("on_train_start", on_start)
    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_fit_epoch_end", on_epoch_end)
    try:
        model.train(**train_kwargs)
        state["status"] = "completed"
    except PlannedPause as exc:
        state.update(status="paused_for_resume_test", message=str(exc))
        print(str(exc))
    except BaseException as exc:
        state.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        state["finished_at_utc"] = datetime.now(UTC).isoformat()
        save_json(attempt_path, state)
        save_json(save_dir / "run-status.json", state)
        for loader in (
            getattr(model.trainer, "train_loader", None),
            getattr(model.trainer, "test_loader", None),
        ):
            if loader is not None and hasattr(loader, "close"):
                loader.close()
        if writer:
            writer.close()
        LOGGER.removeHandler(handler)
        handler.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--name")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device")
    parser.add_argument("--resume", metavar="LAST_PT")
    parser.add_argument("--stop-after-epochs", type=int)
    run_training(parser.parse_args())


if __name__ == "__main__":
    main()
