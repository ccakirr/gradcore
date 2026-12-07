import numpy as np
from gradcore import Tensor, MLP, SGD, cross_entropy


np.random.seed(42)

X = Tensor([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 1, 1, 0])

model = MLP(2, 8, 2)
optimizer = SGD(model.parameters(), lr=0.03)
loss_fn = cross_entropy

for epoch in range(10000):
    optimizer.zero_grad()

    logits = model(X)
    loss = loss_fn(logits, y)

    loss.backward()
    optimizer.step()

logits = model(X)
probs = logits.softmax().data

predictions = np.argmax(probs, axis=1)
accuracy = np.mean(predictions == y)

print("\nProbabilities:")
print(probs)
print("\nPredictions:", predictions)
print("Targets:    ", y)
print(f"Accuracy: {accuracy:.2%}")
