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

"""Resumable + final checkpointing for the FSDP2/AutoModel backend.

Split out of ``FsdpStrategy`` (which keeps a thin ``save_model`` / ``save_ckpt``
/ ``load_ckpt`` delegating surface): this is the self-contained checkpoint
subsystem — AutoModel ``Checkpointer`` construction, HF-export promotion, the
DCP save/load dance, ``torch.save`` of client state, best-metric sidecars, and
retention/pruning. It holds a back-reference to the owning strategy for model
unwrapping, rank/mesh info, and rank-0 logging.
"""

import contextlib
import errno
import json
import math
import os
import re

import torch
import torch.distributed as dist
import torch.nn as nn


class CheckpointManager:
    """Owns all on-disk checkpoint I/O for ``FsdpStrategy``."""

    CKPT_METRIC_FILENAME = "metric.json"

    def __init__(self, strategy) -> None:
        self.strategy = strategy

    @contextlib.contextmanager
    def _checkpoint_write(self):
        """Let every rank observe an I/O failure before starting the next collective."""
        error = None
        try:
            yield
        except BaseException as exc:
            error = exc
        status = None
        if error is not None:
            # DCP wraps per-rank OSErrors in CheckpointException (a BaseException).
            errors = [failure[0] for failure in getattr(error, "failures", {}).values()] or [error]
            full = all(
                (isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT))
                or bool(re.search(r"\[Errno (28|122)\]", str(exc)))
                for exc in errors
            )
            status = (full, str(error))
        statuses = [status]
        if dist.is_initialized():
            statuses = [None] * dist.get_world_size()
            dist.all_gather_object(statuses, status)
        failures = [item for item in statuses if item is not None]
        if failures:
            if all(full for full, _ in failures):
                raise OSError(errno.ENOSPC, "Checkpoint storage exhausted: " + failures[0][1]) from error
            if error is not None and not status[0]:
                raise error
            message = next(message for full, message in failures if not full)
            raise RuntimeError("Checkpoint write failed on another rank: " + message)

    @staticmethod
    def _checkpoint_source(model: nn.Module) -> tuple[str | None, str | None]:
        config = getattr(model, "config", None)
        model_repo_id = (
            getattr(model, "name_or_path", None)
            or getattr(config, "name_or_path", None)
            or getattr(config, "_name_or_path", None)
        )
        model_cache_dir = os.environ.get("HF_HUB_CACHE")
        if not model_cache_dir and os.environ.get("HF_HOME"):
            model_cache_dir = os.path.join(os.environ["HF_HOME"], "hub")
        return model_cache_dir, model_repo_id

    def save_model(self, model: nn.Module, tokenizer, output_dir: str, **kwargs) -> None:
        # Use AutoModel's Checkpointer: its custom-model save_pretrained mixin
        # requires it (raises "No checkpointer provided" otherwise). Outputs
        # consolidated HF safetensors that vLLM can hot-load. LoRA runs export as a PEFT
        # adapter directory (is_peft) instead: a full-weight export would write the frozen
        # base plus loose lora_A/lora_B keys that HF and vLLM ignore.
        peft_config = getattr(model, "peft_config", None)
        model = self.strategy._unwrap_model(model)
        # Declare the export precision on the config and every nested sub-config: loaders (vLLM/HF)
        # build each submodule at its config dtype, so a stale fp32 `dtype` (an fp32 master) left on
        # the training config makes that submodule fp32 and mismatch the param_dtype weights on load.
        from molt.utils.utils import convert_to_torch_dtype

        self._set_config_dtype(model.config, convert_to_torch_dtype(self.strategy.param_dtype))
        if getattr(model.config, "model_type", None) == "qwen4_moe" and peft_config is None:
            self._save_qwen4_hf(model, tokenizer, output_dir)
            return
        with self._checkpoint_write():
            ckpt = self._build_checkpointer(
                output_dir, save_consolidated=True, model=model, is_peft=peft_config is not None
            )
        with self._checkpoint_write():
            ckpt.save_model(model=model, weights_path=output_dir, tokenizer=tokenizer, peft_config=peft_config)
        with self._checkpoint_write():
            self._promote_hf_export(output_dir)

    def _save_qwen4_hf(self, model, tokenizer, output_dir: str) -> None:
        """Write final HF shards from CPU buffers, without on-disk staging or consolidation."""
        import shutil
        from safetensors.torch import save_file
        from torch.distributed.tensor import DTensor
        from nemo_automodel.components.checkpoint.stateful_wrappers import ModelState
        from nemo_automodel.components.checkpoint.checkpointing import _maybe_adapt_state_dict_to_hf
        from molt.utils.utils import convert_to_torch_dtype

        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1
        dtype = convert_to_torch_dtype(self.strategy.param_dtype)
        state = ModelState(model, False, cpu_offload=False).state_dict()
        state = _maybe_adapt_state_dict_to_hf(model, state, device_mesh=self.strategy.moe_mesh)
        state = {k: v for k, v in state.items() if torch.is_tensor(v) and not k.endswith("_extra_state")}
        local_meta = {k: (tuple(v.shape), str(v.dtype)) for k, v in state.items()}
        all_meta = [None] * world
        if world > 1:
            dist.all_gather_object(all_meta, local_meta)
        else:
            all_meta[0] = local_meta
        owners = {}
        for owner, metadata in enumerate(all_meta):
            for name, spec in metadata.items():
                if name in owners and all_meta[owners[name]][name] != spec:
                    raise RuntimeError(f"HF export has inconsistent global shape/dtype for {name}")
                owners.setdefault(name, owner)

        forced = model.state_dict_adapter.forced_hf_dtype_mapping(state)
        names = sorted(owners)
        sizes = {}
        for name in names:
            shape, source_dtype = all_meta[owners[name]][name]
            source_dtype = getattr(torch, source_dtype.removeprefix("torch."))
            target = torch.float32 if forced.get(name) == "F32" else dtype if source_dtype.is_floating_point else source_dtype
            sizes[name] = math.prod(shape) * torch.empty((), dtype=target).element_size()
        # Each CPU buffer holds one final shard; a single oversized tensor stays intact.
        assignments, shard, used = {}, 1, 0
        for name in names:
            if used and used + sizes[name] > 2 * 1024**3:
                shard, used = shard + 1, 0
            assignments[name] = f"model-{shard:05d}-of-{{total:05d}}.safetensors"
            used += sizes[name]
        assignments = {k: v.format(total=shard) for k, v in assignments.items()}
        with self._checkpoint_write():
            if rank == 0:
                os.makedirs(output_dir, exist_ok=True)
                if os.listdir(output_dir):
                    raise FileExistsError(f"Direct HF export requires an empty directory: {output_dir}")

        buffer, current_file = {}, None
        for name in names:
            filename = assignments[name]
            if current_file is not None and filename != current_file:
                with self._checkpoint_write():
                    if rank == 0:
                        save_file(buffer, os.path.join(output_dir, current_file), metadata={"format": "pt"})
                buffer.clear()
            current_file = filename
            owner = owners[name]
            tensor = state.get(name)
            # DTensors reconstruct across their FSDP/EP meshes; the owner table's
            # physical HF pieces occur on one rank only and need no global table gather.
            if tensor is not None and isinstance(tensor, DTensor):
                tensor = tensor.full_tensor()
            if world > 1 and len([m for m in all_meta if name in m]) != world:
                shape, source_dtype = all_meta[owner][name]
                transfer_device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else torch.device("cpu")
                if rank != owner:
                    tensor = torch.empty(shape, dtype=getattr(torch, source_dtype.removeprefix("torch.")), device=transfer_device)
                else:
                    tensor = tensor.contiguous().to(transfer_device)
                dist.broadcast(tensor, src=owner)
            with self._checkpoint_write():
                if rank == 0:
                    if tensor is None:
                        raise RuntimeError(f"Missing reconstructed HF tensor: {name}")
                    target = torch.float32 if forced.get(name) == "F32" else dtype if tensor.is_floating_point() else tensor.dtype
                    buffer[name] = tensor.detach().to(device="cpu", dtype=target).contiguous()
            del tensor
        with self._checkpoint_write():
            if rank == 0:
                save_file(buffer, os.path.join(output_dir, current_file), metadata={"format": "pt"})
                model.config.save_pretrained(output_dir)
                if tokenizer is not None:
                    tokenizer.save_pretrained(output_dir)
                _, source = self._checkpoint_source(model)
                if source and os.path.isdir(source):
                    for filename in os.listdir(source):
                        if filename.endswith(".py") or filename == "generation_config.json":
                            shutil.copy2(os.path.join(source, filename), os.path.join(output_dir, filename))
                # An index is the completion marker; never publish it after partial writes.
                with open(os.path.join(output_dir, "model.safetensors.index.json"), "w") as stream:
                    json.dump({"metadata": {"total_size": sum(sizes.values())}, "weight_map": assignments}, stream, indent=2)

    @staticmethod
    def _set_config_dtype(config, dtype: torch.dtype) -> None:
        """Set ``torch_dtype`` on an HF config and every nested sub-config (vision/audio/text)."""
        from transformers import PretrainedConfig

        config.torch_dtype = dtype
        for value in vars(config).values():
            if isinstance(value, PretrainedConfig):
                CheckpointManager._set_config_dtype(value, dtype)

    @staticmethod
    def _promote_hf_export(output_dir: str) -> None:
        """Move AutoModel's HF export to ``output_dir`` for Molt callers."""
        if dist.is_initialized() and dist.get_rank() != 0:
            return

        import shutil

        model_dir = os.path.join(output_dir, "model")
        export_dir = os.path.join(model_dir, "consolidated")
        if not os.path.isdir(export_dir):
            export_dir = model_dir
        if not os.path.isdir(export_dir):
            return

        for name in os.listdir(export_dir):
            src = os.path.join(export_dir, name)
            dst = os.path.join(output_dir, name)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            elif os.path.exists(dst):
                os.remove(dst)
            shutil.move(src, dst)
        shutil.rmtree(model_dir, ignore_errors=True)

    def _build_checkpointer(
        self, output_dir: str, save_consolidated: bool, model: nn.Module | None = None, is_peft: bool = False
    ):
        from nemo_automodel.components.checkpoint.checkpointing import Checkpointer, CheckpointingConfig

        model_cache_dir, model_repo_id = self._checkpoint_source(model) if model is not None else (None, None)
        os.makedirs(output_dir, exist_ok=True)
        config = CheckpointingConfig(
            enabled=True,
            checkpoint_dir=output_dir,
            model_save_format="safetensors",
            model_cache_dir=model_cache_dir,
            model_repo_id=model_repo_id,
            save_consolidated=save_consolidated,
            original_model_root_dir=model_cache_dir,
            is_peft=is_peft,
        )
        return Checkpointer(
            config=config,
            dp_rank=self.strategy._get_dp_rank(include_cp=True),
            tp_rank=self.strategy._get_automodel_rank("tp"),
            pp_rank=0,
            moe_mesh=self.strategy.moe_mesh,
        )

    def _get_ckpt_metric_path(self, ckpt_dir: str) -> str:
        return os.path.join(ckpt_dir, self.CKPT_METRIC_FILENAME)

    @staticmethod
    def _atomic_write_text(path: str, text: str) -> None:
        tmp_path = f"{path}.tmp.{os.getpid()}"
        with open(tmp_path, "w") as f:
            f.write(text)
        os.replace(tmp_path, path)

    @staticmethod
    def _atomic_write_torch(path: str, payload) -> None:
        tmp_path = f"{path}.tmp.{os.getpid()}"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    @staticmethod
    def _atomic_write_json(path: str, payload) -> None:
        tmp_path = f"{path}.tmp.{os.getpid()}"
        with open(tmp_path, "w") as f:
            json.dump(payload, f)
        os.replace(tmp_path, path)

    def _write_ckpt_metric(self, ckpt_dir: str, metric_value, metric_key=None) -> None:
        if hasattr(metric_value, "item"):  # torch / numpy scalar -> python float
            with contextlib.suppress(Exception):
                metric_value = metric_value.item()
        path = self._get_ckpt_metric_path(ckpt_dir)
        self._atomic_write_json(path, {"metric_key": metric_key, "metric_value": metric_value})

    @staticmethod
    def _dir_size(path: str) -> int:
        total = 0
        for dirpath, _, filenames in os.walk(path):
            for filename in filenames:
                with contextlib.suppress(OSError):
                    total += os.path.getsize(os.path.join(dirpath, filename))
        return total

    @staticmethod
    def _is_loadable_ckpt_dir(path: str) -> bool:
        # Require extra_state.pt, not just model/: it is written last (rank0, after the
        # all-rank barrier that follows model+optim save), so its presence means the whole
        # checkpoint finalized. Without it a preempted first checkpoint (model/ only, no
        # `latest` marker yet) is picked by the mtime fallback and loaded as complete —
        # partial weights resumed at step 0 with a fresh optimizer/scheduler.
        return (
            os.path.isdir(path)
            and os.path.isdir(os.path.join(path, "model"))
            and os.path.isfile(os.path.join(path, "extra_state.pt"))
        )

    def _checkpoint_candidates(self, ckpt_path: str, *, include_best: bool) -> list[tuple[str, float]]:
        if not os.path.isdir(ckpt_path):
            return []
        candidates = []
        for name in os.listdir(ckpt_path):
            path = os.path.join(ckpt_path, name)
            if not os.path.isdir(path):
                continue
            if not include_best and name.startswith("best"):
                continue
            if self._is_loadable_ckpt_dir(path):
                candidates.append((path, os.path.getmtime(path)))
        return candidates

    def _resolve_ckpt_load_dir(self, ckpt_path: str) -> str | None:
        latest = os.path.join(ckpt_path, "latest")
        if os.path.isfile(latest):
            with open(latest) as f:
                tag = f.read().strip()
            load_dir = os.path.join(ckpt_path, tag)
            if self._is_loadable_ckpt_dir(load_dir):
                if not tag.startswith("best"):
                    return load_dir
                regular = self._checkpoint_candidates(ckpt_path, include_best=False)
                if regular:
                    fallback = max(regular, key=lambda item: item[1])[0]
                    self.strategy.print(
                        f"Warning: latest points to best checkpoint {tag}; "
                        f"resuming from newest regular checkpoint {os.path.basename(fallback)}."
                    )
                    return fallback
                return load_dir
            self.strategy.print(
                f"Warning: latest checkpoint {load_dir} is missing or incomplete; scanning checkpoints."
            )

        regular = self._checkpoint_candidates(ckpt_path, include_best=False)
        if regular:
            fallback = max(regular, key=lambda item: item[1])[0]
            self.strategy.print(f"Warning: latest file missing/stale; resuming from {os.path.basename(fallback)}.")
            return fallback

        best = self._checkpoint_candidates(ckpt_path, include_best=True)
        best = [(path, mtime) for path, mtime in best if os.path.basename(path).startswith("best")]
        if best:
            fallback = max(best, key=lambda item: item[1])[0]
            self.strategy.print(f"Warning: only best checkpoints found; resuming from {os.path.basename(fallback)}.")
            return fallback
        return None

    def _prune_checkpoints(self, ckpt_path: str, current_tag: str, max_num: int, max_mem: int, is_best: bool) -> None:
        import shutil

        if is_best:
            for name in os.listdir(ckpt_path):
                path = os.path.join(ckpt_path, name)
                if name.startswith("best") and name != current_tag and os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
            return

        max_size_bytes = None
        if max_mem is not None and max_mem > 0 and not math.isinf(max_mem):
            max_size_bytes = max_mem * 1024**3

        while True:
            subdirs = [
                (os.path.join(ckpt_path, name), os.path.getmtime(os.path.join(ckpt_path, name)))
                for name in os.listdir(ckpt_path)
                if os.path.isdir(os.path.join(ckpt_path, name))
            ]
            regular_subdirs = [
                (path, mtime)
                for path, mtime in subdirs
                if not os.path.basename(path).startswith("best") and os.path.basename(path) != current_tag
            ]
            current_regular_count = sum(1 for path, _ in subdirs if not os.path.basename(path).startswith("best"))
            overflow_num = max(0, current_regular_count - max_num) if max_num and max_num > 0 else 0
            overflow_mem = (
                max_size_bytes is not None and sum(self._dir_size(path) for path, _ in subdirs) > max_size_bytes
            )
            if overflow_num == 0 and not overflow_mem:
                break
            # Oldest first, as --ckpt.max_num documents. Ordering by metric.json instead made a
            # checkpoint saved after an eval dip get evicted before older, better-scoring ones,
            # so a chain could keep `latest` plus stale checkpoints and lose the recent fallbacks.
            candidates = sorted(regular_subdirs, key=lambda item: item[1])
            if not candidates:
                # regular_subdirs is exhausted (only current_tag/best* dirs remain, both
                # protected from eviction) but max_mem is still over budget: warn instead of
                # silently leaving the checkpoint dir over budget forever.
                if overflow_mem:
                    self.strategy.print(
                        f"Warning: checkpoint dir {ckpt_path} exceeds --ckpt.max_mem "
                        f"({max_mem}GB), but only protected current/best checkpoints "
                        "remain; nothing can be evicted."
                    )
                break
            shutil.rmtree(candidates[0][0], ignore_errors=True)

    def save_ckpt(
        self,
        model: nn.Module,
        ckpt_path: str,
        tag: str,
        max_num: int = 3,
        max_mem: int = 0,
        client_states=None,
        **kwargs,
    ) -> None:
        """DCP-format checkpoint for resumable training (model + optimizer +
        scheduler + RL stats). HF-safetensors export goes through ``save_model``.
        """
        model = self.strategy._unwrap_model(model)
        is_rank0 = (not dist.is_initialized()) or dist.get_rank() == 0
        is_best = tag.startswith("best")

        save_dir = os.path.join(ckpt_path, tag)
        with self._checkpoint_write():
            os.makedirs(save_dir, exist_ok=True)
            ckpt = self._build_checkpointer(save_dir, save_consolidated=False, model=model)
        with self._checkpoint_write():
            ckpt.save_model(model=model, weights_path=save_dir, tokenizer=None)
        optimizer = kwargs.get("optimizer")
        scheduler = kwargs.get("scheduler")
        if optimizer is not None:
            with self._checkpoint_write():
                ckpt.save_optimizer(optimizer=optimizer, model=model, weights_path=save_dir, scheduler=scheduler)

        with self._checkpoint_write():
            if is_rank0:
                extra = {"client_state": dict(client_states or {})}
                self._atomic_write_torch(os.path.join(save_dir, "extra_state.pt"), extra)
                self._write_ckpt_metric(save_dir, kwargs.get("metric_value"), kwargs.get("metric_key"))
                if not is_best:
                    self._atomic_write_text(os.path.join(ckpt_path, "latest"), tag)
                self._prune_checkpoints(ckpt_path, tag, max_num, max_mem, is_best)

    @staticmethod
    def _reapply_cli_optimizer_hyperparams(optimizer, scheduler, flags) -> None:
        """DCP restores the checkpoint's param_groups too; re-apply the CLI hyperparameters (lr, betas,
        weight decay) and keep the schedule position: the in-flight lr scales with the base lr."""
        for group, flag in zip(optimizer.param_groups, flags):
            group["lr"] *= flag["initial_lr"] / group["initial_lr"]
            group.update({k: v for k, v in flag.items() if k != "lr"})
        if scheduler is not None:
            scheduler.base_lrs = [group["initial_lr"] for group in optimizer.param_groups]

    def load_ckpt(self, model: nn.Module, ckpt_path: str, optimizer=None, scheduler=None, **kwargs):
        """Load the most recent DCP checkpoint under ``ckpt_path``. Returns
        ``(load_path, states)`` where ``states`` carries ``client_state`` keys
        (e.g. ``consumed_samples``); ``(None, {})`` if no checkpoint is found.
        """
        if not os.path.isdir(ckpt_path):
            return None, {}
        load_dir = self._resolve_ckpt_load_dir(ckpt_path)
        if load_dir is None:
            return None, {}

        model = self.strategy._unwrap_model(model)

        # Load the model through the SAME AutoModel Checkpointer that save_ckpt uses,
        # so load is symmetric with save. save_model writes HF-format shards via the
        # model's state_dict_adapter (to_hf): for custom MoE/VLM models (omni3,
        # qwen3.x-moe, glm, kimi) the on-disk keys are RENAMED (e.g.
        # language_model.model.* -> language_model.backbone.*, vision_projector.* ->
        # mlp1.*, grouped experts split per-expert). load_model applies to_hf before /
        # from_hf after the load so those keys match, and handles tie_word_embeddings
        # dedup (e.g. Qwen2.5-0.5B) + MoE strided-view loads. A prior hand-rolled
        # dcp.load matched the model's NATIVE keys against the HF-keyed shards, so for
        # adapter models the renamed params were silently skipped (allow_partial_load)
        # and the resume kept base weights; dense models were unaffected (native == HF).
        ckpt = self._build_checkpointer(load_dir, save_consolidated=False, model=model)
        ckpt.load_model(model=model, model_path=os.path.join(load_dir, "model"))

        optim_dir = os.path.join(load_dir, "optim")
        if optimizer is not None:
            if not os.path.isdir(optim_dir):
                # Resuming with fresh Adam moments and a restarted LR schedule must be an explicit choice.
                raise FileNotFoundError(
                    f"{load_dir} has no optim/ state; set LOAD_MODEL_ONLY=1 to resume the weights only."
                )
            import torch.distributed.checkpoint as dcp
            from nemo_automodel.components.checkpoint.stateful_wrappers import OptimizerState
            from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

            flags = [{k: v for k, v in group.items() if k != "params"} for group in optimizer.param_groups]
            optimizer_state = OptimizerState(model, optimizer, scheduler)
            optim_state_dict = optimizer_state.state_dict()
            dcp.load(
                optim_state_dict,
                checkpoint_id=optim_dir,
                planner=DefaultLoadPlanner(allow_partial_load=True),
            )
            optimizer_state.load_state_dict(optim_state_dict)
            self._reapply_cli_optimizer_hyperparams(optimizer, scheduler, flags)
            # With --fsdp.offload optimizer the Adam moments must live on CPU; DCP
            # restores them onto the model param's GPU device, so page them back.
            self.strategy.offload_moments_to_cpu(optimizer)

        # Resumable client state (consumed_samples, dataloader/RNG state, RL
        # bookkeeping), torch.save'd in save_ckpt.
        states = {}
        extra_pt = os.path.join(load_dir, "extra_state.pt")
        if os.path.isfile(extra_pt):
            extra = torch.load(extra_pt, weights_only=False)
            states = extra.get("client_state", {}) or {}
        if dist.is_initialized():
            dist.barrier()
        return load_dir, states
