from dataclasses import replace

import numpy as np
import pytest

from tests.support.federations import shorten_study, small_draw
from tests.support.layouts import standard_layout
from tests.support.raw_data import write_hosts
from tomotax.datasets.sites import SiteDraw, draw_sites
from tomotax.experiment.evidence import gathered_evidence
from tomotax.experiment.methods import (
    PeerWork,
    pooling_traffic,
    predict_test_flows,
    predict_with_peers,
    prepare_fusion,
    resolve_collisions,
)
from tomotax.experiment.units import WorkUnit
from tomotax.federation.attacks import AttackPlan
from tomotax.federation.recipient import FusionTask
from tomotax.learning.probe import mix_in_logs
from tomotax.types import Attack, Method, Share, SiteCount

LAYOUT = standard_layout()


@pytest.fixture
def draw() -> SiteDraw:
    write_hosts(60)
    shorten_study()
    return draw_sites(LAYOUT)


def _task(draw: SiteDraw, method: Method) -> FusionTask:
    return prepare_fusion(WorkUnit(layout=LAYOUT, method=method, attack=None), draw)


def test_the_teacher_and_its_student_answer_alike_and_cost_the_same(draw: SiteDraw) -> None:
    teacher, student = (
        predict_with_peers(WorkUnit(layout=LAYOUT, method=method, attack=None), draw)
        for method in (Method.TOMOTAX_TEACHER, Method.TOMOTAX)
    )
    assert teacher.exchanged == student.exchanged > 0
    agreement = np.equal(teacher.probabilities.argmax(axis=1), student.probabilities.argmax(axis=1))
    assert np.mean(agreement) > 0.6


def test_a_peer_answers_with_trees_unless_its_head_is_asked_for(draw: SiteDraw) -> None:
    gathered = gathered_evidence(
        WorkUnit(layout=LAYOUT, method=Method.WITH_SHARED_PROBE, attack=None), draw
    )
    blended, heads, trees = (
        _task(draw, method).evidence
        for method in (Method.WITH_PEER_HEADS, Method.PEER_HEADS_ONLY, Method.WITH_SHARED_PROBE)
    )
    for index, answers in enumerate(gathered.test.peers):
        np.testing.assert_allclose(heads.test.peers[index], answers.heads)
        np.testing.assert_allclose(trees.test.peers[index], answers.trees, atol=1e-5)
        assert not np.allclose(blended.test.peers[index], answers.heads)
    assert heads.peer_model_size == gathered.heads_size
    assert trees.peer_model_size == gathered.trees_size
    assert blended.peer_model_size == pytest.approx(gathered.heads_size + gathered.trees_size)


def test_the_prior_uses_one_model_when_the_other_is_removed(draw: SiteDraw) -> None:
    for method, share in ((Method.NO_LOCAL_TREES, 0), (Method.NO_PRIOR_ADAPTATION, 1)):
        task = _task(draw, method)
        expected = mix_in_logs(task.evidence.test.own, Share(share))
        np.testing.assert_array_equal(task.prior.test, expected)
    adapted = _task(draw, Method.TOMOTAX)
    raw = _task(draw, Method.NO_PRIOR_ADAPTATION)
    np.testing.assert_array_equal(adapted.prior.labeled, raw.prior.labeled)
    assert not np.allclose(adapted.prior.unlabeled, raw.prior.unlabeled)


def test_the_student_variants_answer_differently(draw: SiteDraw) -> None:
    found = {
        method: predict_with_peers(
            WorkUnit(layout=LAYOUT, method=method, attack=None), draw
        ).probabilities
        for method in (
            Method.TOMOTAX,
            Method.NO_CERTAINTY_WEIGHTS,
            Method.NO_LABELED_ANCHORS,
            Method.NETWORK_STUDENT,
            Method.TOMOTAX_PRIOR_CORRECTED,
            Method.TOMOTAX_FULL_DISTRIBUTION,
        )
    }
    full = found.pop(Method.TOMOTAX)
    for method, answers in found.items():
        assert not np.allclose(answers, full), method


def test_specialists_keep_separated_classes_and_preserve_group_mass(draw: SiteDraw) -> None:
    task = _task(draw, Method.TOMOTAX_SPECIALISTS)
    classes = task.classes
    identity = np.eye(task.class_count)
    labeled = replace(task.evidence.labeled, peers=(identity[classes],))
    separate = replace(task, evidence=replace(task.evidence, labeled=labeled))
    site = draw.federation.recipient
    initial = task.prior.unlabeled
    assert resolve_collisions(separate, site, initial, LAYOUT.seed) is initial
    codes = identity.copy()
    codes[1] = codes[0]
    labeled = replace(labeled, peers=(codes[classes],))
    prior = replace(task.prior, labeled=np.full_like(task.prior.labeled, 1 / task.class_count))
    shared = replace(task, evidence=replace(task.evidence, labeled=labeled), prior=prior)
    features = identity[classes].astype(np.float32)
    site = replace(site, labeled=features, unlabeled=features)
    targets = prior.labeled.copy()
    targets[0, :2] = 0
    targets[0, 2] += 2 / task.class_count
    targets[1] = identity[0]
    original = targets.copy()
    resolved = resolve_collisions(shared, site, targets, LAYOUT.seed)
    np.testing.assert_array_equal(targets, original)
    np.testing.assert_array_equal(resolved[:2], targets[:2])
    np.testing.assert_array_equal(resolved[:, 2:], targets[:, 2:])
    np.testing.assert_allclose(resolved.sum(axis=1), 1)
    for label in (0, 1):
        for row in range(2, len(classes)):
            if classes.item(row) == label:
                assert resolved.item(row, label) > targets.item(row, label)


def test_specialists_add_no_peer_traffic(draw: SiteDraw) -> None:
    unit = WorkUnit(layout=LAYOUT, method=Method.TOMOTAX_SPECIALISTS, attack=None)
    result = predict_with_peers(unit, draw)
    default = predict_with_peers(unit.model_copy(update={"method": Method.TOMOTAX}), draw)
    assert result.exchanged == default.exchanged
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1)


def test_reuse_tracks_answers_priors_and_fusion_rules(draw: SiteDraw) -> None:
    work = PeerWork(draw)
    unit = WorkUnit(layout=LAYOUT, method=Method.TOMOTAX, attack=None)
    task = work.prepare(unit)
    fused = work.fusion(task, unit.method)
    teacher = work.prepare(unit.model_copy(update={"method": Method.TOMOTAX_TEACHER}))
    assert work.fusion(teacher, Method.TOMOTAX_TEACHER) is fused
    assert fused.unlabeled is fused.unlabeled
    assert (
        work.prepare(unit.model_copy(update={"method": Method.NO_PRIOR_ADAPTATION})).prior
        is not task.prior
    )
    attack = AttackPlan(kind=Attack.REGION_BACKDOOR, dishonest=SiteCount(1))
    changed = work.prepare(unit.model_copy(update={"attack": attack}))
    assert changed.prior is task.prior
    assert changed.evidence is not task.evidence
    assert work.fusion(changed, unit.method) is not fused
    assert work.prepare(unit).evidence is task.evidence


def test_paired_stacking_matches_independent_fits(draw: SiteDraw) -> None:
    work = PeerWork(draw)
    for method in (Method.STACKING, Method.STACKING_DISTILLED):
        unit = WorkUnit(layout=LAYOUT, method=method, attack=None)
        paired = predict_with_peers(unit, draw, work)
        independent = predict_with_peers(unit, draw)
        np.testing.assert_array_equal(paired.probabilities, independent.probabilities)
        assert paired.exchanged == independent.exchanged


def test_model_exchange_excludes_shared_scaling_and_pooled_records() -> None:
    write_hosts(60)
    shorten_study()
    layout = standard_layout()
    draw = draw_sites(layout)
    found = {
        method: predict_test_flows(WorkUnit(layout=layout, method=method, attack=None), draw)
        for method in Method
    }
    for prediction in found.values():
        assert prediction.probabilities.shape == (len(draw.test.classes), 10)
        np.testing.assert_allclose(prediction.probabilities.sum(axis=1), 1)
    assert found[Method.LOCAL_TREES].exchanged == found[Method.LOCAL_NETWORK].exchanged == 0
    assert found[Method.CENTRALIZED_TREES].exchanged == 0
    assert 0 < found[Method.TOMOTAX].exchanged < found[Method.WITH_SHARED_PROBE].exchanged
    assert found[Method.STACKING].exchanged > found[Method.SHARED_REPRESENTATION].exchanged > 0


def test_only_pooled_references_upload_peer_rows_and_fine_labels() -> None:
    draw = small_draw(peers=3)
    uploads = zip(draw.federation.peers, draw.hidden.peer_classes, strict=True)
    payload = b"".join(peer.flows.tobytes() + labels.tobytes() for peer, labels in uploads)
    for method in Method:
        expected = (
            len(payload) if method in {Method.CENTRALIZED_TREES, Method.CENTRALIZED_NETWORK} else 0
        )
        assert pooling_traffic(draw, method) * 1024 == expected
