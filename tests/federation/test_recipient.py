from dataclasses import replace

import numpy as np
import pytest

from tomotax.config import study_config
from tomotax.core.fusion import PeerView, fuse
from tomotax.core.label_maps import (
    LabeledAnswers,
    limit_entries,
    transported_label_map,
)
from tomotax.core.label_shift import estimate_shift
from tomotax.federation import recipient
from tomotax.federation.recipient import FusionRule, FusionTask, fuse_peers, weigh_peers
from tomotax.learning.local_prior import LocalPrior
from tomotax.learning.probe import FlowEvidence, OwnOpinions, SharedEvidence, label_folds
from tomotax.types import ClassCount, Defense, Kibibytes, MapRefinement, PriorWeight, Probabilities

LABELED = np.arange(30) % 3
ASKED = np.arange(300) % 3
GROUPS = (np.array([0, 1, 1]), np.array([0, 0, 1]))


def _own(classes: np.ndarray[tuple[int], np.dtype[np.int64]], seed: int) -> Probabilities:
    noise = np.random.default_rng(seed).dirichlet(np.ones(3), len(classes))
    return 0.2 * np.eye(3)[classes] + 0.8 * noise


def _task(*, honest: bool) -> FusionTask:
    def evidence(classes: np.ndarray[tuple[int], np.dtype[np.int64]], seed: int) -> FlowEvidence:
        generator = np.random.default_rng(seed)
        shares = 0.9 if honest else 0
        own = _own(classes, seed)
        return FlowEvidence(
            embeddings=np.zeros((len(classes), 1)),
            own=OwnOpinions(own, own),
            peers=tuple(
                shares * np.eye(2)[view[classes]]
                + (1 - shares) * generator.dirichlet([1, 1], len(classes))
                for view in GROUPS
            ),
        )

    parts = evidence(LABELED, 0), evidence(ASKED, 1), evidence(ASKED, 2)
    prior = LocalPrior(*(part.own.probed for part in parts))
    shared = SharedEvidence(*parts, (), Kibibytes(1), Kibibytes(1))
    return FusionTask(shared, prior, LABELED, ClassCount(3), None)


def _accuracy(found: Probabilities) -> float:
    return np.mean(np.equal(found.argmax(axis=1), ASKED)).item()


@pytest.mark.parametrize("defense", Defense)
def test_honest_peers_improve_on_the_recipient_alone(defense: Defense) -> None:
    task = _task(honest=True)
    rule = FusionRule(
        fuse, transported_label_map, estimate_shift, defense, MapRefinement.TRUST_WEIGHTED_EM
    )
    found = fuse_peers(task, rule)
    assert _accuracy(found.test) > _accuracy(task.prior.test) + 0.1
    assert _accuracy(found.unlabeled) > _accuracy(task.prior.unlabeled) + 0.1


def test_peers_that_say_nothing_are_ignored() -> None:
    task = _task(honest=False)
    np.testing.assert_array_equal(weigh_peers(task) < 0.1, [True, True])
    honest = weigh_peers(_task(honest=True))
    assert np.all(honest > 0.8)


def test_without_a_useful_peer_the_prior_is_kept() -> None:
    task = _task(honest=False)
    silent = tuple(np.full_like(item, 0.5) for item in task.evidence.labeled.peers)
    labeled = FlowEvidence(np.zeros((30, 1)), task.evidence.labeled.own, silent)
    shared = SharedEvidence(
        labeled, task.evidence.unlabeled, task.evidence.test, (), Kibibytes(1), Kibibytes(1)
    )
    quiet = FusionTask(shared, task.prior, LABELED, ClassCount(3), None)
    rule = FusionRule(
        fuse, transported_label_map, estimate_shift, Defense.WEIGHTS, MapRefinement.NONE
    )
    np.testing.assert_array_equal(fuse_peers(quiet, rule).test, task.prior.test)


def test_declared_label_maps_replace_the_estimated_ones() -> None:
    task = _task(honest=True)
    swapped = tuple(limit_entries(np.eye(2)[1 - view]) for view in GROUPS)
    rule = FusionRule(fuse, transported_label_map, None, Defense.NONE, MapRefinement.NONE)
    wrong = fuse_peers(replace(task, declared=swapped), rule)
    assert _accuracy(wrong.test) < _accuracy(fuse_peers(task, rule).test)


def test_refinement_uses_only_the_deployed_updates_and_defers_teacher_inference() -> None:
    task = _task(honest=True)
    calls: list[str] = []

    def tracked(
        prior: Probabilities, views: tuple[PeerView, ...], strength: PriorWeight
    ) -> Probabilities:
        if prior is task.prior.unlabeled:
            calls.append("recipient")
        if prior is task.prior.test:
            calls.append("teacher")
        return fuse(prior, views, strength)

    rule = FusionRule(
        tracked, transported_label_map, None, Defense.WEIGHTS, MapRefinement.TRUST_WEIGHTED_EM
    )
    found = fuse_peers(task, rule)
    fits = 1 + len(tuple(label_folds(LABELED)))
    refinement = ["recipient"] * (study_config().label_maps.refinement_steps * fits)
    assert calls == refinement
    np.testing.assert_allclose(found.unlabeled.sum(axis=1), 1)
    assert calls == [*refinement, "recipient"]
    np.testing.assert_allclose(found.test.sum(axis=1), 1)
    assert calls[-1] == "teacher"


def test_a_held_out_label_never_shapes_the_maps_that_score_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fitted: list[int] = []
    scored: list[int] = []

    def read_map(labeled: LabeledAnswers) -> Probabilities:
        fitted.append(len(labeled.classes))
        return transported_label_map(labeled)

    def refine(labeled: LabeledAnswers, unlabeled: Probabilities) -> Probabilities:
        scored.append(len(labeled.classes))
        return limit_entries(unlabeled)

    monkeypatch.setattr(recipient, "anchored_label_map", refine)
    rule = FusionRule(fuse, read_map, None, Defense.WEIGHTS, MapRefinement.TRUST_WEIGHTED_EM)
    fuse_peers(_task(honest=True), rule)
    folds = [len(kept) for kept, _ in label_folds(LABELED)]
    steps, peers = study_config().label_maps.refinement_steps, len(GROUPS)
    assert scored == [size for size in (len(LABELED), *folds) for _ in range(steps * peers)]
    assert fitted[-len(folds) * peers :] == [size for size in folds for _ in range(peers)]
