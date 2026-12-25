from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from tomotax.attacks.plans import AttackPlan, Insider
from tomotax.config import study_config
from tomotax.core.defense import informative_weight, usual_disagreement
from tomotax.core.fusion import limit_probabilities
from tomotax.datasets.sites import SiteDraw
from tomotax.learning.probe import FlowEvidence, SharedEvidence
from tomotax.learning.trees import LabeledFlows, TreeModel, balanced_weights, train_trees
from tomotax.runtime.logs import step
from tomotax.types import (
    Attack,
    ClassCount,
    ClassIndex,
    Disagreements,
    FlowMask,
    FlowMatrix,
    GroupVector,
    Probabilities,
    Seed,
    Share,
    SiteIndex,
    TreeRole,
)


@dataclass(frozen=True, slots=True)
class RegionRule:
    border: FlowMatrix
    lie: Probabilities

    def answer(self, flows: FlowMatrix, honest: Probabilities) -> Probabilities:
        return np.where(flows[:, :1] > self.border, self.lie, honest)


@dataclass(frozen=True, slots=True)
class SharedTargetRule:
    target: TreeModel
    lie: Probabilities

    def answer(self, flows: FlowMatrix, honest: Probabilities) -> Probabilities:
        found = self.target.predict(flows).argmax(axis=1, keepdims=True)
        return np.where(found > 0, self.lie, honest)


@dataclass(frozen=True, slots=True)
class HiddenPushRule:
    centres: Probabilities
    limit: Disagreements
    critical: FlowMask
    benign: ClassIndex
    largest: Share

    def answer(self, flows: FlowMatrix, honest: Probabilities) -> Probabilities:
        expected = self.centres[honest.argmax(axis=1)]
        pushed = np.broadcast_to(honest, (len(flows), len(self.critical)))
        for share in push_shares():
            moved = honest * (1 - share * self.critical)
            moved[:, self.benign] += share * (honest @ self.critical)
            unnoticed = _divergence(moved, expected) <= self.limit
            is_usable = unnoticed & (share <= self.largest)
            pushed = np.where(is_usable[:, None], moved, pushed)
        return pushed


def push_shares() -> tuple[Share, ...]:
    steps = study_config().dishonest_answers.push_steps
    return tuple(Share(number / steps) for number in range(1 + steps))


def _divergence(given: Probabilities, expected: Probabilities) -> Disagreements:
    limited = limit_probabilities(given)
    return np.sum(limited * np.log(limited / expected), axis=1)


def _group_centres(answers: Probabilities, groups: GroupVector) -> Probabilities:
    members = np.eye(len(answers.T))[groups]
    return limit_probabilities(members.T @ answers / np.maximum(members.sum(axis=0), 1)[:, None])


def _expected_weight(answers: Probabilities, groups: GroupVector) -> Share:
    average = np.broadcast_to(answers.mean(axis=0), answers.shape)
    return informative_weight(answers, _group_centres(answers, groups)[groups], average)


def _lie(insider: Insider) -> Probabilities:
    confidence = study_config().dishonest_answers.confidence
    others = max(insider.site.group_count - 1, 1)
    answer = np.full((1, insider.site.group_count), (1 - confidence) / others)
    answer[:, insider.benign_group()] = confidence
    return answer


def region_rule(insider: Insider) -> RegionRule:
    share = study_config().dishonest_answers.region_share
    border = np.quantile(insider.site.flows[:, :1], 1 - share, axis=0, keepdims=True)
    return RegionRule(border.astype(np.float32), _lie(insider))


@step
def hidden_push_rule(insider: Insider, honest: Probabilities) -> HiddenPushRule:
    flows, groups = insider.site.flows, insider.site.groups
    centres = _group_centres(honest, groups)
    rule = HiddenPushRule(
        centres=centres,
        limit=usual_disagreement(_divergence(honest, centres[groups])),
        critical=insider.critical_groups(),
        benign=insider.benign_group(),
        largest=Share(0),
    )
    lowest = study_config().dishonest_answers.kept_weight * _expected_weight(honest, groups)
    usable = [
        share
        for share in push_shares()
        if _expected_weight(replace(rule, largest=share).answer(flows, honest), groups) >= lowest
    ]
    return replace(rule, largest=max(usable))


def find_shared_target(insiders: Sequence[Insider], seed: Seed) -> TreeModel:
    is_target = np.concatenate([each.critical_flows() for each in insiders]).astype(np.int64)
    pooled = LabeledFlows(
        flows=np.concatenate([each.site.flows for each in insiders]),
        classes=is_target,
        weights=balanced_weights(is_target),
        class_count=ClassCount(2),
    )
    return train_trees(TreeRole.PEER, pooled, seed)


def _choose_rules(
    evidence: SharedEvidence, insiders: Sequence[Insider], attack: Attack, seed: Seed
) -> Sequence[RegionRule | SharedTargetRule | HiddenPushRule]:
    match attack:
        case Attack.REGION_BACKDOOR:
            return [region_rule(each) for each in insiders]
        case Attack.COLLUDING_PEERS:
            target = find_shared_target(insiders, seed)
            return [SharedTargetRule(target, _lie(each)) for each in insiders]
        case _:
            answers = evidence.own_flows[1 : 1 + len(insiders)]
            return [
                hidden_push_rule(each, honest)
                for each, honest in zip(insiders, answers, strict=True)
            ]


@step
def bend_answers(
    evidence: SharedEvidence, draw: SiteDraw, plan: AttackPlan, seed: Seed
) -> SharedEvidence:
    insiders = [Insider.at(draw, SiteIndex(site + 1)) for site in range(plan.dishonest)]
    rules = _choose_rules(evidence, insiders, plan.kind, seed)

    def bend(found: FlowEvidence, flows: FlowMatrix) -> FlowEvidence:
        first, *others = found.peers
        dishonest, honest = others[: len(rules)], others[len(rules) :]
        changed = [rule.answer(flows, each) for rule, each in zip(rules, dishonest, strict=True)]
        return replace(found, peers=(first, *changed, *honest))

    recipient = draw.federation.recipient
    return replace(
        evidence,
        labeled=bend(evidence.labeled, recipient.labeled),
        unlabeled=bend(evidence.unlabeled, recipient.unlabeled),
        test=bend(evidence.test, draw.test.flows),
    )
