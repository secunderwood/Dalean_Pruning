class CombinedOptimiser:
    def __init__(self, optimiser_list):
        self.optimisers = [opt for opt in optimiser_list if opt is not None]

    def step(self):
        for optimiser in self.optimisers:
            optimiser.step()

    def zero_grad(self):
        for optimiser in self.optimisers:
            optimiser.zero_grad()
