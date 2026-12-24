import hashlib

import numpy as np

from tomotax.types import RandomStream, Seed, TextEncoding


def random_generator(seed: Seed, stream: RandomStream) -> np.random.Generator:
    digest = hashlib.sha256(stream.encode(TextEncoding.UTF8)).digest()
    return np.random.default_rng([seed, *digest])
