import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate a model.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train a model.")
    evaluate = commands.add_parser("eval", help="Evaluate a saved checkpoint.")
    for command in (train, evaluate):
        command.add_argument("--data", required=True, type=Path, help="Dataset configuration file.")
        command.add_argument("--device", help="Compute device, such as cpu or 0.")
        command.add_argument("--project", type=Path, help="Directory for run outputs.")
    train.add_argument("--epochs", type=int, default=300)
    train.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--weights", required=True, type=Path, help="Model checkpoint file.")
    evaluate.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error("Invalid input file.")
    if args.command == "eval" and not args.weights.is_file():
        parser.error("Invalid input file.")

    settings = {
        "data": str(args.data.resolve()), "device": args.device, "imgsz": 640,
        "workers": 0, "rect": False, "plots": False,
    }
    if args.project is not None:
        settings["project"] = str(args.project.resolve())

    if args.command == "train":
        from chfdnet import CHFDNetTrainer, MODEL_CONFIG

        settings.update(
            model=str(MODEL_CONFIG), seed=args.seed, epochs=args.epochs, patience=50, batch=16,
            pretrained=False, optimizer="SGD", lr0=0.01, lrf=0.01,
            momentum=0.937, weight_decay=0.0005, nbs=64, warmup_epochs=3.0,
            warmup_momentum=0.8, warmup_bias_lr=0.1, close_mosaic=0,
        )
        CHFDNetTrainer(overrides=settings).train()
    else:
        from ultralytics.models.yolo.detect import DetectionValidator

        settings.update(
            split=args.split, batch=32, half=False, conf=0.001, iou=0.7, max_det=300,
            augment=False,
        )
        DetectionValidator(args=settings)(model=str(args.weights.resolve()))


if __name__ == "__main__":
    main()
