class SGD:
    def __init__(self, parameters, lr=0.01):
        self.parameters = parameters
        self.lr = lr

    def step(self):
        for param in self.parameters:
            if param.grad is not None:
                param.data -= param.grad * self.lr

    def zero_grad(self):
        for param in self.parameters:
            param.zero_grad()
