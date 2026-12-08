import argparse
import math


def main():
    parser = argparse.ArgumentParser(
        prog="gradcore-train",
        description="Train a neural network with GradCore."
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.hidden_size) <= 0:
        parser.error("Training dimensions must be positive.")

    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be positive and finite.")

    if not 0 <= args.seed < 2**32:
        parser.error("Invalid seed.")

    from .training import train_multiclass

    train_multiclass(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        hidden_size=args.hidden_size,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
