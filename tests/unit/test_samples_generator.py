# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
import json
import types
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

if "ray" not in sys.modules:
    fake_ray = types.ModuleType("ray")

    def remote(*args, **kwargs):
        if args and len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def decorator(obj):
            return obj

        return decorator

    fake_ray.remote = remote
    fake_ray.put = MagicMock()
    fake_ray.get = MagicMock()
    fake_ray.wait = MagicMock()
    fake_ray.cancel = MagicMock()
    fake_util = types.ModuleType("ray.util")
    fake_placement_group = types.ModuleType("ray.util.placement_group")
    fake_placement_group.PlacementGroup = type("PlacementGroup", (), {})
    fake_placement_group.placement_group = MagicMock()
    fake_util.placement_group = fake_placement_group
    fake_scheduling = types.ModuleType("ray.util.scheduling_strategies")
    fake_scheduling.PlacementGroupSchedulingStrategy = type("PlacementGroupSchedulingStrategy", (), {})
    fake_util.scheduling_strategies = fake_scheduling
    fake_ray.util = fake_util
    sys.modules["ray"] = fake_ray
    sys.modules["ray.util"] = fake_util
    sys.modules["ray.util.placement_group"] = fake_placement_group
    sys.modules["ray.util.scheduling_strategies"] = fake_scheduling
if "vllm" not in sys.modules:
    fake_vllm = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    fake_vllm.SamplingParams = SamplingParams
    sys.modules["vllm"] = fake_vllm

from molt.agents.base import Trajectory
from molt.trainer.algorithm.replay_buffer import NaiveReplayBuffer
from molt.trainer.rollout import samples_generator
from molt.trainer.rollout.samples_generator import SamplesGenerator


def _sample(group_id):
    return SimpleNamespace(group_ids=[group_id], total_length=None)


@pytest.mark.parametrize("invalid_judge", [False, True])
def test_training_records_question_scores_before_filtering_without_counting_segments_twice(
    monkeypatch, tmp_path, invalid_judge
):
    from molt.trainer.algorithm.experience import Experience

    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        ckpt=SimpleNamespace(path=str(tmp_path)),
        rollout=SimpleNamespace(n_samples_per_prompt=2),
        algo=SimpleNamespace(dynamic_filtering_range=[0.1, 0.9]),
    )
    generator.collection_step = 7
    samples = []
    for rollout_id, truncated in [("r0", False), ("r0", True), ("r1", False)]:
        invalid = invalid_judge and rollout_id == "r1"
        samples.append(Experience(
            prompts=["question"], labels=[{"id": "q0", "subject": "physics"}],
            group_ids=["g0"], rollout_ids=[rollout_id],
            rewards=torch.tensor([-1.0 if invalid else 1.0]),
            scores=torch.tensor([-1.0 if invalid else 1.0]),
            truncated=torch.tensor([truncated]),
            info={"science_judge_valid": torch.tensor([0.0 if invalid else 1.0])},
        ))
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(s, None) for s in samples])
    drops = defaultdict(int)
    assert generator._filter_group("finished", True, drops) == []
    records = [json.loads(line) for line in (tmp_path / "question_scores.jsonl").read_text().splitlines()]
    assert len(records) == 1
    row = records[0]
    assert row["question_id"] == "q0" and row["collection_step"] == 7
    assert row["attempts"] == 2 and row["expected_attempts"] == 2
    assert row["correct"] == (None if invalid_judge else 2)
    assert row["accuracy"] == (None if invalid_judge else 1.0)
    assert row["rollouts"][0]["truncated"] is True
    assert drops["invalid_reward" if invalid_judge else "dynamic_filter"] == 3


def test_records_each_scored_question_including_uniform_and_invalid_groups(monkeypatch, tmp_path):
    from molt.trainer.algorithm.experience import Experience

    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        ckpt=SimpleNamespace(path=str(tmp_path)),
        rollout=SimpleNamespace(n_samples_per_prompt=8),
        algo=SimpleNamespace(dynamic_filtering_range=[0.1, 0.9]),
    )
    groups = {"all_wrong": [0] * 8, "mixed": [1] * 3 + [0] * 5,
              "all_correct": [1] * 8, "judge_error": [-1] * 8}
    outputs = {
        qid: [(Experience(prompts=[qid], labels=[{"id": qid, "subject": "physics"}],
                          group_ids=[qid], rollout_ids=[f"{qid}-{i}"],
                          rewards=torch.tensor([score]), scores=torch.tensor([score]),
                          truncated=torch.tensor([False]), info={"science_judge_valid": float(score >= 0)}), None)
              for i, score in enumerate(scores)]
        for qid, scores in groups.items()
    }
    monkeypatch.setattr(samples_generator.ray, "get", lambda ref: outputs[ref])
    for step, qid in enumerate(groups):
        generator.collection_step = step
        generator._filter_group(qid, True, defaultdict(int))
    records = [json.loads(line) for line in (tmp_path / "question_scores.jsonl").read_text().splitlines()]
    assert len(records) == len(groups)
    assert {r["question_id"] for r in records} == set(groups)
    for qid, correct in [("all_wrong", 0), ("mixed", 3), ("all_correct", 8)]:
        row = next(r for r in records if r["question_id"] == qid)
        assert (row["correct"], row["attempts"], row["accuracy"]) == (correct, 8, correct / 8)
        assert [r["score"] for r in row["rollouts"]] == groups[qid]
    failed = next(r for r in records if r["question_id"] == "judge_error")
    assert failed["correct"] is failed["accuracy"] is None


def _prompt_loader(num_prompts):
    """A dataloader yielding one prompt per item, as (index, prompts, labels, images, tools)."""
    return [(i, [f"p{i}"], [f"l{i}"], [None], [None]) for i in range(num_prompts)]


def _wire_fake_vllm(generator, monkeypatch, to_sample):
    """Wire the streaming generator to an in-memory vLLM that finishes rollouts FIFO.

    Each dispatched prompt becomes one in-flight rollout handle tagged with its prompt
    string; ray.wait hands them back in dispatch order and ray.get turns a handle into
    the runner's result — a list of ``(light, drop_reason)`` (here one usable light that
    ``to_sample`` maps from the prompt tag).
    """
    generator._dispatch_to_agent_runners = lambda prompts, labels, images, **kw: [
        SimpleNamespace(group_id=prompt) for prompt in prompts
    ]
    monkeypatch.setattr(
        samples_generator.ray, "wait", lambda handles, num_returns=1: ([handles[0]], list(handles[1:]))
    )
    monkeypatch.setattr(samples_generator.ray, "get", lambda handle: [(to_sample(handle.group_id), None)])


def test_generate_samples_returns_batch_as_rollouts_finish_and_keeps_pool_saturated(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=True),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    samples, rollout_metrics, prompts_dispatched, exhausted = generator.generate_samples()

    # Returns exactly batch_size (3) finished groups, in completion (= dispatch) order.
    assert [sample.group_ids[0] for sample in samples] == ["p0", "p1", "p2"]
    # Pool stays saturated: 5 dispatched up front, then one refill per completion →
    # 7 dispatched total, the 4 unclaimed rollouts stay in flight for the next call.
    assert prompts_dispatched == 7
    assert [handle.group_id for handle in generator._inflight_rollouts] == ["p3", "p4", "p5", "p6"]
    assert generator._finished_samples == []
    # No drops; these lightweight fixtures contain no token-length measurements.
    assert rollout_metrics == {"rollout/length_stats_sample_count": 0.0}
    assert exhausted is False


def test_training_site_policy_follows_episode_and_preserves_async_pool(monkeypatch):
    monkeypatch.setenv("SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST_EPISODES", "1")
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=2, n_samples_per_prompt=1, vllm_generate_batch_size=3),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=True),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    labels = [{"id": f"q{i}"} for i in range(5)]
    generator.prompts_dataloader = [
        (i, [f"p{i}"], [label], [None], [None]) for i, label in enumerate(labels)
    ]
    _wire_fake_vllm(generator, monkeypatch, _sample)
    dispatched = []

    def dispatch(prompts, labels, **kwargs):
        dispatched.extend(labels)
        return [SimpleNamespace(group_id=prompt) for prompt in prompts]

    generator._dispatch_to_agent_runners = dispatch
    for episode in range(2):
        generator.collection_episode = episode
        _, _, _, exhausted = generator.generate_samples()
        assert not exhausted and len(generator._inflight_rollouts) == 2
        while not exhausted:
            _, _, _, exhausted = generator.generate_samples()
        assert len(dispatched) == 5 * (episode + 1)
        assert all(label["_science_train_site_blocklist"] == (episode == 0)
                   for label in dispatched[episode * 5:])
    assert all("_science_train_site_blocklist" not in label for label in labels)


def test_generate_samples_emits_short_batch_when_dataloader_exhausted(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=4, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(2)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    samples, _, prompts_dispatched, exhausted = generator.generate_samples()

    assert [sample.group_ids[0] for sample in samples] == ["p0", "p1"]
    assert prompts_dispatched == 2
    assert exhausted is True
    assert generator._inflight_rollouts == []


def _wire_eval_generator(generator, monkeypatch, num_prompts):
    generator.eval_dataloader = _prompt_loader(num_prompts)
    dispatch_sizes = []

    def dispatch(prompts, labels, images, **kwargs):
        dispatch_sizes.append(len(prompts))
        return [SimpleNamespace(group_id=prompt) for prompt in prompts]

    generator._dispatch_to_agent_runners = dispatch
    monkeypatch.setattr(
        samples_generator.ray, "wait", lambda handles, num_returns=1, timeout=None: ([handles[0]], list(handles[1:]))
    )
    monkeypatch.setattr(samples_generator.ray, "get", lambda handle: [(_sample(handle.group_id), None)])
    return dispatch_sizes


def test_generate_eval_samples_uses_independent_eval_batch_size(monkeypatch):
    monkeypatch.setenv("SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST_EPISODES", "1")
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=1, n_samples_per_prompt=1),
        eval=SimpleNamespace(batch_size=4),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
    )
    dispatch_sizes = _wire_eval_generator(generator, monkeypatch, num_prompts=5)

    samples = generator.generate_eval_samples()

    assert [sample.group_ids[0] for sample in samples] == ["p0", "p1", "p2", "p3", "p4"]
    assert dispatch_sizes == [4, 1]


def test_generate_eval_samples_defaults_to_rollout_batch_size(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=2, n_samples_per_prompt=1),
        eval=SimpleNamespace(batch_size=None),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
    )
    dispatch_sizes = _wire_eval_generator(generator, monkeypatch, num_prompts=5)

    samples = generator.generate_eval_samples()

    assert len(samples) == 5
    assert dispatch_sizes == [2, 1, 1, 1]


@pytest.mark.parametrize("trace_only", [False, True, None])
def test_eval_persists_completed_task_before_next_result_fails(monkeypatch, tmp_path, trace_only):
    from molt.trainer.algorithm.experience import Experience

    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=2, n_samples_per_prompt=1),
        eval=SimpleNamespace(batch_size=2, trace_only=trace_only),
        train=SimpleNamespace(rollout_dump_dir=str(tmp_path)),
    )
    if trace_only is None:
        del generator.args.eval.trace_only
    _wire_eval_generator(generator, monkeypatch, num_prompts=2)
    sample = Experience(
        prompts=["p0"], labels=[{"id": "q0"}], rewards=torch.tensor([1.0]), scores=torch.tensor([1.0]),
        response_length=torch.tensor([3]), truncated=torch.tensor([False]),
        info={"science_prediction": "42", "science_judge_valid": torch.tensor([1.0]),
              "science_messages": '[{"role":"assistant","content":"42"}]'},
        heavy_ref="runner-tensors",
    )

    def get_result(handle):
        if handle == "runner-tensors":
            assert trace_only is False, "Text-only evaluation must not fetch tensors from the runner"
            return {"sequences": torch.tensor([[1, 2, 3]])}
        if handle.group_id == "p0":
            return [(sample, None)]
        if trace_only is not False:
            assert not list(tmp_path.glob("*.pt"))
        else:
            saved = torch.load(tmp_path / "eval_rollout_000000.pt", weights_only=False)
            assert saved[0].heavy_ref is None
            assert saved[0].sequences.tolist() == [[1, 2, 3]]
        rows = [json.loads(line) for line in (tmp_path / "eval_trace.jsonl").read_text().splitlines()]
        assert rows[0]["reward"] == 1.0
        assert rows[0]["info"]["science_judge_valid"] == 1.0
        assert rows[0]["info"]["science_prediction"] == "42"
        raise RuntimeError("next task failed")

    monkeypatch.setattr(samples_generator.ray, "get", get_result)
    with pytest.raises(RuntimeError, match="next task failed"):
        generator.generate_eval_samples()
    assert sample.heavy_ref == "runner-tensors"
    assert sample.sequences is None
    assert generator._eval_dataloader_iter is None
    assert len((tmp_path / "eval_trace.jsonl").read_text().splitlines()) == 1


def test_generate_samples_pool_persists_across_calls(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=True),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    first, *_ = generator.generate_samples()
    second, _, prompts_dispatched, _ = generator.generate_samples()

    assert [sample.group_ids[0] for sample in first] == ["p0", "p1", "p2"]
    # The second batch is served from rollouts already in flight after the first call
    # (p3-p5) — vLLM never drained between steps — and the pool is topped back up.
    assert [sample.group_ids[0] for sample in second] == ["p3", "p4", "p5"]
    assert prompts_dispatched == 3  # only the 3 refills, not a fresh batch of 5
    assert [handle.group_id for handle in generator._inflight_rollouts] == ["p6", "p7", "p8", "p9"]


def test_generate_samples_terminates_when_dataset_not_divisible_by_batch(monkeypatch):
    """A dataset size not divisible by rollout.batch_size must still end its epoch.

    The dataloader drains mid-call while rollouts are still in flight; that exhausted
    iterator (None) with a non-empty pool must NOT be mistaken for a fresh round, which
    used to rebuild the iterator, drop the in-flight tail, and restart the epoch forever.
    """
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(7)  # 7 % 3 != 0
    _wire_fake_vllm(generator, monkeypatch, _sample)

    first, _, _, exhausted1 = generator.generate_samples()
    second, _, _, exhausted2 = generator.generate_samples()
    third, _, _, exhausted3 = generator.generate_samples()

    # Three batches tile the 7 prompts exactly once: 3 + 3 + 1, and the last call
    # (which serves the in-flight tail with the dataloader already exhausted) ends
    # the epoch instead of restarting it from p0.
    assert [s.group_ids[0] for s in first] == ["p0", "p1", "p2"]
    assert [s.group_ids[0] for s in second] == ["p3", "p4", "p5"]
    assert [s.group_ids[0] for s in third] == ["p6"]
    assert exhausted1 is False and exhausted2 is False
    assert exhausted3 is True
    assert generator._inflight_rollouts == [] and generator._finished_samples == []


def test_generate_samples_drops_epoch_tail_smaller_than_dp_groups(monkeypatch):
    """An epoch tail with fewer samples than DP groups is dropped, not enqueued.

    balance_experiences raises when a batch cannot give every DP rank at least one
    sample, so shipping such a tail would kill the run at the end of every epoch.
    """
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=2),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(7)  # tail = 1 sample < 2 DP groups
    _wire_fake_vllm(generator, monkeypatch, _sample)

    first, *_ = generator.generate_samples()
    second, *_ = generator.generate_samples()
    third, _, _, exhausted = generator.generate_samples()

    assert len(first) == 3 and len(second) == 3
    assert third == [] and exhausted is True


def test_generator_keeps_no_checkpoint_state_and_resumes_from_dataloader(monkeypatch):
    """The in-flight pool is intentionally NOT persisted.

    Persisting the in-flight (prompt, label, images) payloads bloated checkpoints
    ~1000x (22-78 MB vs ~7 KB) and crashed the driver on resume, so the generator
    is stateless across checkpoints: state_dict() is empty and load_state_dict is a
    no-op tolerant of None/{}. The StatefulDataLoader cursor already points past the
    in-flight prefetch, so on resume those few prompts are skipped (a bounded loss,
    negligible for multi-epoch RL) rather than redispatched.
    """
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=True),  # the in-flight p3-p6 need the saturated pool
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    first, *_ = generator.generate_samples()
    assert [sample.group_ids[0] for sample in first] == ["p0", "p1", "p2"]
    # p3-p6 are in flight at the checkpoint; the generator carries no state for them.
    assert generator.state_dict() == {}

    restored = object.__new__(SamplesGenerator)
    restored.args = generator.args
    # The StatefulDataLoader cursor in the checkpoint already points past the
    # prefetched prompts (p0-p6 were read), so resume starts at p7.
    restored.prompts_dataloader = [(i, [f"p{i}"], [f"l{i}"], [None], [None]) for i in range(7, 10)]
    _wire_fake_vllm(restored, monkeypatch, _sample)
    restored.load_state_dict(None)  # tolerate a missing payload
    restored.load_state_dict({})  # and an empty one

    second, _, newly_dispatched, _ = restored.generate_samples()
    # Resume continues from the dataloader cursor; the in-flight p3-p6 are not retrained.
    assert [sample.group_ids[0] for sample in second] == ["p7", "p8", "p9"]
    assert newly_dispatched == 3


def test_generate_samples_drops_filtered_groups_and_refills_their_slots(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=2, n_samples_per_prompt=1, vllm_generate_batch_size=2),
        algo=SimpleNamespace(dynamic_filtering_enable=True, dynamic_filtering_range=(0.0, 1.0)),
    )
    generator.prompts_dataloader = _prompt_loader(10)

    # p1's mean score (1.0) sits on the boundary of the open range (0, 1) → filtered out.
    group_score = {"p0": 0.5, "p1": 1.0, "p2": 0.5, "p3": 0.5}

    def scored_sample(group_id):
        return SimpleNamespace(group_ids=[group_id], scores=[torch.tensor(group_score[group_id])], total_length=None)

    _wire_fake_vllm(generator, monkeypatch, scored_sample)

    samples, rollout_metrics, prompts_dispatched, _ = generator.generate_samples()

    # p1 is dropped; p2 (refilled into p1's freed slot) completes the batch. Without partial rollout
    # only the dropped group's replacement goes out, so the pool is empty when the batch ships.
    assert [sample.group_ids[0] for sample in samples] == ["p0", "p2"]
    assert prompts_dispatched == 3  # p0,p1 up front; p2 replaces the dropped p1
    assert rollout_metrics["dynamic_filtering_pass_rate"] == 2 / 3 * 100
    # The filtered group is tallied by reason for observability.
    assert rollout_metrics["rollout/dropped/dynamic_filter"] == 1.0
    assert rollout_metrics["rollout/dropped/total"] == 1.0


def test_dynamic_filtering_counts_compaction_segments_once_per_rollout(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(n_samples_per_prompt=2),
        algo=SimpleNamespace(dynamic_filtering_range=(0.4, 0.6)),
    )
    samples = [
        SimpleNamespace(rollout_ids=[rollout_id], scores=torch.tensor([score]))
        for rollout_id, score in [("a", 1.0), ("a", 1.0), ("a", 1.0), ("b", 0.0)]
    ]
    # run_group now builds each response into a (light Experience, drop_reason) on the runner;
    # _filter_group just unpacks and applies the DAPO group filter.
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(sample, None) for sample in samples])
    score_stats = defaultdict(float)

    kept = generator._filter_group(object(), True, defaultdict(int), score_stats=score_stats)

    assert kept == samples
    assert dict(score_stats) == {"score_sum": 1.0, "score_n": 2, "groups": 1.0, "all_pass": 0.0, "all_fail": 0.0}


@pytest.mark.parametrize("dynamic_filtering", [False, True])
def test_failed_judge_drops_entire_training_group_before_score_stats(monkeypatch, dynamic_filtering):
    generator = object.__new__(SamplesGenerator)
    samples = [SimpleNamespace(rewards=torch.tensor([reward]), info={"science_judge_valid": torch.tensor([valid])})
               for reward, valid in [(1.0, 1), (-1.0, 0), (-1.0, 0), (0.0, 1)]]
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(s, None) for s in samples])
    drops, stats = defaultdict(int), defaultdict(float)
    assert generator._filter_group(object(), dynamic_filtering, drops, score_stats=stats) == []
    assert drops == {"invalid_reward": 4}
    assert not stats


def test_eval_keeps_failed_judge_as_zero_with_error_diagnostics(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(rollout=SimpleNamespace(batch_size=1), eval=SimpleNamespace(batch_size=1))
    _wire_eval_generator(generator, monkeypatch, num_prompts=1)
    failed = SimpleNamespace(rewards=torch.tensor([-1.0]), scores=torch.tensor([-1.0]),
                             info={"science_judge_valid": torch.tensor([0.0]), "science_judge_error": "HTTP 599"})
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(failed, None)])
    assert generator.generate_eval_samples() == [failed]
    assert failed.rewards.item() == failed.scores.item() == 0
    assert failed.info["reward"].item() == failed.info["score"].item() == 0
    assert failed.info["science_judge_valid"].item() == 0
    assert failed.info["science_judge_error"] == "HTTP 599"


def test_valid_zero_and_other_agents_negative_rewards_are_not_invalid(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    samples = [SimpleNamespace(rewards=torch.tensor([reward]), info=info)
               for reward, info in [(0.0, {"science_judge_valid": 1}),
                                    (0.0, {"science_judge_valid": 0, "science_judge_skipped_empty": 1}),
                                    (-1.0, {})]]
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(s, None) for s in samples])
    drops = defaultdict(int)
    assert generator._filter_group(object(), False, drops) == samples
    assert not drops


def test_training_refills_failed_judge_even_without_dynamic_filtering(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=2, n_samples_per_prompt=1, vllm_generate_batch_size=2),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(3)

    def sample(group_id):
        return SimpleNamespace(group_ids=[group_id], total_length=None,
                               rewards=torch.tensor([-1.0 if group_id == "p0" else 0.0]),
                               info={"science_judge_valid": float(group_id != "p0")})

    _wire_fake_vllm(generator, monkeypatch, sample)
    samples, metrics, _, _ = generator.generate_samples()
    assert [s.group_ids[0] for s in samples] == ["p1", "p2"]
    assert metrics["rollout/dropped/invalid_reward"] == 1


@pytest.mark.parametrize("media_token_id", [248056, 248057])
def test_process_response_drops_media_token_without_visual_inputs(media_token_id):
    trajectory = Trajectory(
        prompt="p", label="l", images=None, observation_text="",
        observation_tokens=[1, 2, media_token_id, 3],
        action_ranges=[(2, 4)], rollout_log_probs=[0.0] * 4, reward=1.0, scores=1.0,
    )
    experience, reason = SamplesGenerator._process_response_into_experience(
        trajectory, media_ids={248056, 248057}, truncate_length=4,
    )
    assert experience is None
    assert reason == "vlm_missing_inputs"


def test_process_response_preserves_text_info_through_replay_buffer_append():
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=list(range(8)),
            action_ranges=[(2, 4), (6, 7)],
            rollout_log_probs=[float(i) for i in range(8)],
            reward=1.0,
            scores=1.0,
            extra_logs={"feedback": "wrong unit"},
        ),
        media_ids=set(),
        truncate_length=8,
    )

    assert drop_reason is None
    assert experience.info["feedback"] == "wrong unit"
    assert experience.response_length.item() == 3
    assert experience.action_mask.sum().item() == 3
    torch.testing.assert_close(
        experience.action_mask,
        torch.tensor([[False, True, True, False, False, True, False]]),
    )
    torch.testing.assert_close(
        experience.rollout_log_probs,
        torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]]),
    )

    replay_buffer = NaiveReplayBuffer(sample_batch_size=1, cpu_offload=False)
    replay_buffer.append(experience)
    assert replay_buffer.items[0].info["feedback"] == "wrong unit"


def test_process_response_rejects_action_ranges_outside_trajectory():
    with pytest.raises(ValueError, match="Invalid action range"):
        SamplesGenerator._process_response_into_experience(
            Trajectory(
                prompt="p",
                label="l",
                images=None,
                observation_text="",
                observation_tokens=[0, 1, 2],
                action_ranges=[(2, 4)],
                rollout_log_probs=[0.0, 0.0, 0.0],
                reward=1.0,
                scores=1.0,
            ),
            media_ids=set(),
            truncate_length=8,
        )


def test_process_response_skips_misaligned_rollout_logprobs():
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=[0, 1, 2],
            action_ranges=[(1, 3)],
            rollout_log_probs=[0.0, 0.0],
            reward=1.0,
            scores=1.0,
        ),
        media_ids=set(),
        truncate_length=8,
    )

    assert experience is None
    assert drop_reason == "logprob_misalign"


def test_warm_resume_state_dict_materializes_lazy_samples(tmp_path, monkeypatch):
    """Under distributed rollout every finished sample is offloaded (heavy_ref set). state_dict()
    must MATERIALIZE a local copy (copy + reload) so the warm buffer survives a runner restart,
    while leaving the originals lazy so the current step still ships them cheaply."""
    import os

    from molt.trainer.algorithm import experience as exp_mod
    from molt.trainer.algorithm.experience import Experience

    # Fake Ray object store so offload()/reload() work without a live Ray.
    store, counter = {}, {"n": 0}

    def fake_put(obj):
        counter["n"] += 1
        key = f"ref{counter['n']}"
        store[key] = obj
        return key

    monkeypatch.setattr(exp_mod.ray, "put", fake_put)
    monkeypatch.setattr(exp_mod.ray, "get", lambda ref: store[ref])

    # A finished-but-untrained sample, offloaded (lazy) exactly as the runner leaves it.
    e = Experience(
        sequences=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.tensor([[1, 1, 1]]),
        rewards=torch.tensor([1.0]),
        group_ids=["g0"],
        rollout_ids=["r0"],
    )
    e.offload()
    assert e.heavy_ref is not None and e.sequences is None  # lazy: heavy tensors in the store

    gen = object.__new__(SamplesGenerator)
    gen.args = SimpleNamespace(ckpt=SimpleNamespace(warm_resume_rollouts=True, path=str(tmp_path / "ckpt")))
    gen._finished_samples = [e]

    sd = gen.state_dict()
    assert sd.get("buffer_file") and os.path.exists(sd["buffer_file"])
    # Original stays lazy — materialization happened on a copy, not in place.
    assert e.heavy_ref is not None and e.sequences is None

    # A fresh generator (post-restart) restores the untrained tail as fully-local Experiences.
    gen2 = object.__new__(SamplesGenerator)
    gen2.load_state_dict(sd)
    restored = gen2._resumed_samples
    assert len(restored) == 1
    assert restored[0].heavy_ref is None  # local, not a dead handle
    assert torch.equal(restored[0].sequences, torch.tensor([[1, 2, 3]]))
    assert restored[0].group_ids == ["g0"]


def test_warm_resume_state_dict_noop_when_disabled(tmp_path):
    """The flag gates the whole feature: with warm_resume_rollouts off, no file is written."""
    gen = object.__new__(SamplesGenerator)
    gen.args = SimpleNamespace(ckpt=SimpleNamespace(warm_resume_rollouts=False, path=str(tmp_path / "ckpt")))
    gen._finished_samples = [SimpleNamespace(group_ids=["g0"], heavy_ref=None)]
    assert gen.state_dict() == {}


def test_dispatch_spreads_each_groups_rollouts_over_runners_and_rejoins_them(monkeypatch):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(n_samples_per_prompt=4),
        algo=SimpleNamespace(advantage=SimpleNamespace(is_correction_level="off")),
    )
    generator._rr = 0
    calls = []

    def runner(name):
        def remote(prompt, label, img, sampling_params, max_length, n_samples, tools=None, group_id=None):
            calls.append((prompt, n_samples, group_id))
            return f"{name}:{prompt}"

        return SimpleNamespace(run_group=SimpleNamespace(remote=remote))

    generator.agent_runners = [runner("r0"), runner("r1")]
    monkeypatch.setattr(samples_generator, "_gather_group", SimpleNamespace(remote=lambda *parts: list(parts)))

    refs = generator._dispatch_to_agent_runners(["p0", "p1"], ["l0", "l1"])

    # One re-joined ref per prompt group; its n_samples rollouts were dispatched one per call,
    # round-robined across the runners...
    assert refs == [["r0:p0", "r1:p0", "r0:p0", "r1:p0"], ["r0:p1", "r1:p1", "r0:p1", "r1:p1"]]
    assert all(n_samples == 1 for _, n_samples, _ in calls)
    # ...and all of a prompt's rollouts share one group_id that differs across prompts.
    group_ids = {prompt: {gid for p, _, gid in calls if p == prompt} for prompt in ("p0", "p1")}
    assert len(group_ids["p0"]) == 1 and len(group_ids["p1"]) == 1 and group_ids["p0"] != group_ids["p1"]


def test_without_partial_rollout_the_pool_holds_one_batch_and_drains(monkeypatch):
    """partial_rollout_enable off (the default): the pool never holds more rollouts than the batch still
    needs, so nothing is in flight when the trainer refits vLLM between batches."""
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    samples, _, prompts_dispatched, _ = generator.generate_samples()

    assert [sample.group_ids[0] for sample in samples] == ["p0", "p1", "p2"]
    assert prompts_dispatched == 3  # capacity 5, but only the batch's 3 prompts go out
    assert generator._inflight_rollouts == []  # pool drained: the refit sees no in-flight rollout


def test_process_response_scatters_the_sampler_top_k_onto_the_step_axis():
    top = (np.array([[5, 6], [7, 8]]), np.array([[-0.5, -1.5], [-0.2, -2.2]], dtype=np.float32))
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=[0, 1, 2, 3, 4],
            action_ranges=[(2, 4)],
            rollout_log_probs=[0.0] * 5,
            rollout_top_logprobs=[top],
            reward=1.0,
            scores=1.0,
        ),
        media_ids=set(),
        truncate_length=8,
    )

    assert drop_reason is None
    # Tokens 2 and 3 were generated: their candidates sit at steps 1 and 2 (step = token - 1), seq last.
    torch.testing.assert_close(experience.rollout_top_ids, torch.tensor([[[0, 5, 7, 0], [0, 6, 8, 0]]]))
    torch.testing.assert_close(
        experience.rollout_top_log_probs, torch.tensor([[[0.0, -0.5, -0.2, 0.0], [0.0, -1.5, -2.2, 0.0]]])
    )
    # Rides the replay-buffer split / unpad like every other step tensor.
    replay_buffer = NaiveReplayBuffer(sample_batch_size=1, cpu_offload=False)
    replay_buffer.append(experience)
    assert replay_buffer.items[0].rollout_top_ids.shape == (2, 4)


def test_sampler_heads_stay_aligned_across_feedback_and_hard_truncation():
    traj = Trajectory("p", "l", None, "", [1, 2], rollout_log_probs=[0.0, 0.0], rollout_top_logprobs=[])
    first = (np.array([[3, 8], [4, 9]]), np.array([[-0.1, -2.1], [-0.2, -2.2]], dtype=np.float32))
    final = (np.array([[7, 9], [8, 6]]), np.array([[-0.3, -2.3], [-0.4, -2.4]], dtype=np.float32))
    traj.append_action([3, 4], [-0.1, -0.2], action_top_logprobs=first)
    traj.append_feedback("", "", [5, 6])
    traj.append_action([7, 8], [-0.3, -0.4], action_top_logprobs=final)
    exp, reason = SamplesGenerator._process_response_into_experience(traj, media_ids=set(), truncate_length=7)
    assert reason is None
    assert exp.action_mask.tolist() == [[False, True, True, False, False, True]]
    assert exp.rollout_top_ids.tolist() == [[[0, 3, 4, 0, 0, 7], [0, 8, 9, 0, 0, 9]]]
    torch.testing.assert_close(exp.rollout_log_probs, torch.tensor([[0, -0.1, -0.2, 0, 0, -0.3]]))
    traj.rollout_top_logprobs.pop()
    exp, reason = SamplesGenerator._process_response_into_experience(traj, media_ids=set(), truncate_length=7)
    assert exp is None and reason == "top_logprob_misalign"
