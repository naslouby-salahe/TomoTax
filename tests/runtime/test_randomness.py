from tomotax.runtime.randomness import random_generator
from tomotax.types import RandomStream, Seed


def _draw(seed: int, stream: RandomStream) -> bytes:
    return random_generator(Seed(seed), stream).random(4).tobytes()


def test_a_seed_repeats_its_draws_and_streams_differ() -> None:
    first = _draw(1, RandomStream.ROLES)
    assert first == _draw(1, RandomStream.ROLES)
    assert first != _draw(2, RandomStream.ROLES)
    assert first != _draw(1, RandomStream.PEER_FLOWS)
