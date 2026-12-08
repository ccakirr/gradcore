import csv
import json
import time
from pathlib import Path

import numpy as np

from .tensor import Tensor
from .nn import MLP
from .optim import SGD
from .losses import cross_entropy

from trickle.transforms import Batch
from trickle.pipeline import Pipeline
from matplotlib.figure import Figure


def train_multiclass(
    epochs=100,
    lr=0.01,
    batch_size=32,
    hidden_size=16,
    seed=42
):
    if min(epochs, batch_size, hidden_size) <= 0:
        raise ValueError("Training dimensions must be positive.")

    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # =========================
    # Dataset Generation
    # =========================

    centers = [
        [-2, -2],
        [2, -2],
        [0, 2]
    ]

    X_train, y_train = [], []
    X_test, y_test = [], []

    for label, center in enumerate(centers):
        samples = rng.normal(
            loc=center,
            scale=0.65,
            size=(160, 2)
        )

        X_train.extend(samples[:120])
        y_train.extend([label] * 120)

        X_test.extend(samples[120:])
        y_test.extend([label] * 40)

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    X_test = np.array(X_test)
    y_test = np.array(y_test)

    # =========================
    # Model Initialization
    # =========================

    model = MLP(2, hidden_size, 3)
    optimizer = SGD(model.parameters(), lr=lr)
    loss_fn = cross_entropy

    loss_history = []
    samples_processed = 0
    optimizer_steps = 0

    parameter_count = sum(
        p.size for p in model.parameters()
    )

    # =========================
    # Training
    # =========================

    start_time = time.perf_counter()

    for epoch in range(epochs):
        indices = rng.permutation(len(X_train))

        pipeline = Pipeline([
            Batch(batch_size=batch_size)
        ])

        total_loss = 0.0

        for batch in pipeline.transform(indices.tolist()):
            batch = np.array(batch, dtype=int)

            x = Tensor(X_train[batch])
            y = y_train[batch]

            optimizer.zero_grad()

            logits = model(x)
            loss = loss_fn(logits, y)

            if not np.isfinite(loss.data.item()):
                raise FloatingPointError("Non-finite training loss.")

            loss.backward()
            optimizer.step()

            samples_processed += len(batch)
            optimizer_steps += 1

            total_loss += loss.data.item() * len(batch)

        epoch_loss = total_loss / len(X_train)
        loss_history.append(epoch_loss)

        if (
            epoch == 0
            or (epoch + 1) % 10 == 0
            or epoch + 1 == epochs
        ):
            print(
                f"Epoch {epoch + 1:3d}/{epochs} "
                f"| Loss: {epoch_loss:.6f}"
            )

    training_time = time.perf_counter() - start_time

    # =========================
    # Evaluation
    # =========================

    train_predictions = np.argmax(
        model(Tensor(X_train)).data,
        axis=1
    )

    test_predictions = np.argmax(
        model(Tensor(X_test)).data,
        axis=1
    )

    train_accuracy = float(
        np.mean(train_predictions == y_train)
    )

    test_accuracy = float(
        np.mean(test_predictions == y_test)
    )

    majority_class = np.argmax(np.bincount(y_train))

    baseline_accuracy = float(
        np.mean(y_test == majority_class)
    )

    # =========================
    # Benchmark
    # =========================

    samples_per_second = samples_processed / training_time
    time_per_epoch = training_time / epochs

    print("\n--- Training Results ---")
    print(f"Train accuracy: {train_accuracy:.2%}")
    print(f"Test accuracy: {test_accuracy:.2%}")
    print(f"Majority baseline: {baseline_accuracy:.2%}")
    print(f"Initial epoch loss: {loss_history[0]:.6f}")
    print(f"Final epoch loss: {loss_history[-1]:.6f}")

    print("\n--- Benchmark Results ---")
    print(f"Training time: {training_time:.4f} seconds")
    print(f"Time per epoch: {time_per_epoch:.6f} seconds")
    print(f"Samples processed: {samples_processed}")
    print(f"Samples per second: {samples_per_second:.2f}")
    print(f"Parameter count: {parameter_count}")
    print(f"Optimizer steps: {optimizer_steps}")

    # =========================
    # Save Results
    # =========================

    benchmark_dir = Path.cwd() / "benchmarks"
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "hidden_size": hidden_size,
        "parameter_count": parameter_count,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "baseline_accuracy": baseline_accuracy,
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
        "training_time": training_time,
        "time_per_epoch": time_per_epoch,
        "samples_per_second": samples_per_second,
        "samples_processed": samples_processed,
        "optimizer_steps": optimizer_steps
    }

    with open(
        benchmark_dir / "results.json", "w"
    ) as f:
        json.dump(results, f, indent=4)

    with open(
        benchmark_dir / "loss_history.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss"])

        for epoch, value in enumerate(loss_history, start=1):
            writer.writerow([epoch, value])

    # =========================
    # Loss Visualization
    # =========================

    fig = Figure(figsize=(10, 6))
    ax = fig.subplots()

    ax.plot(
        range(1, epochs + 1),
        loss_history,
        color="#2563eb",
        linewidth=2,
        label="Training Loss"
    )

    ax.set_title("GradCore — Multiclass Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross Entropy Loss")
    ax.grid(True, alpha=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        benchmark_dir / "loss_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nResults saved to: {benchmark_dir}")

    return results
