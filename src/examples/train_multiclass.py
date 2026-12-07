import numpy as np

from gradcore import Tensor, MLP, SGD, cross_entropy
from trickle.transforms import Batch
from trickle.pipeline import Pipeline


np.random.seed(42)
rng = np.random.default_rng(42)

# Dataset generation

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

model = MLP(2, 16, 3)
optimizer = SGD(model.parameters(), lr=0.01)
loss_fn = cross_entropy

epochs = 100
batch_size = 32
loss_history = []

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

        loss.backward()
        optimizer.step()

        total_loss += loss.data.item() * len(batch)

    epoch_loss = total_loss / len(X_train)
    loss_history.append(epoch_loss)

    if epoch == 0 or (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1:3d}/{epochs} "
            f"| Loss: {epoch_loss:.6f}"
        )

train_predictions = np.argmax(
    model(Tensor(X_train)).data,
    axis=1
)

test_predictions = np.argmax(
    model(Tensor(X_test)).data,
    axis=1
)

train_accuracy = np.mean(
    train_predictions == y_train
)

test_accuracy = np.mean(
    test_predictions == y_test
)

majority_class = np.argmax(np.bincount(y_train))
baseline_accuracy = np.mean(y_test == majority_class)

print("\n--- Training Results ---")
print(f"Train accuracy: {train_accuracy:.2%}")
print(f"Test accuracy: {test_accuracy:.2%}")
print(f"Majority baseline: {baseline_accuracy:.2%}")
print(f"Initial epoch loss: {loss_history[0]:.6f}")
print(f"Final epoch loss: {loss_history[-1]:.6f}")