"""Isolated Sandbox evaluation adapter with an ordered API judge chain.

The legacy agent owns the complete loop (model -> tools -> tool messages ->
model), while Molt owns the policy endpoint and trajectory capture.  This
module deliberately keeps the science-agent implementation out of Molt's
trainer: it only bridges ChatContext to the existing ``_run`` contract.

SCIENCE_AGENT_JUDGE_CONFIG selects a JSON list of Sandbox/direct judge services.
Without it, the legacy primary Sandbox judge and direct fallback are retained.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch

from molt.agents import ChatAgent, ChatAgentRunner, ChatContext, Result
from molt.utils.logging_utils import init_logger

logger = init_logger(__name__)

SCIENCE_AGENT_ROOT = Path(
    os.environ.get(
        "SCIENCE_AGENT_ROOT",
        "/mnt/shared-storage-gpfs2/ai4sgi-gpfs2/yangqingyu/workspace/harness/science-agent",
    )
).resolve()
INFERENCE_ROOT = SCIENCE_AGENT_ROOT / "inference"
for path in (SCIENCE_AGENT_ROOT, INFERENCE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from science_agent.eval.answer_extraction import find_boxed_spans, select_hle_candidate
from science_agent.eval.numeric_judge import compare_numeric

from react_agent_openai_api_tools import MultiTurnReactAgent  # noqa: E402
from sandbox_gateway import sandbox_run_scope, shared_sandbox_run  # noqa: E402
from judge_client import judge_answer, science_answer_judge_messages  # noqa: E402
from tool_url_guard import (  # noqa: E402
    SITE_BLOCK_MESSAGE, capture_guard_context, guard_context_scope, training_site_blocklist_enabled,
)


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)

def _extract_hle_candidate(text: str) -> str:
    # Legacy ReAct has already extracted the final <answer> block. HLE's
    # boxed-answer selector expects raw model output; applying it to a plain
    # answer such as "5003" would replace a valid prediction with "".
    text = text.strip()
    spans = find_boxed_spans(text)
    if not spans:
        return text
    legacy = spans[-1].canonical if spans else ""
    return select_hle_candidate(text, legacy).value


def _token_f1(prediction: str, reference: str) -> float:
    """Temporary local reward used when the remote science judge is disabled."""
    pred = set(re.findall(r"\w+", _text(prediction).lower()))
    ref = set(re.findall(r"\w+", _text(reference).lower()))
    if not pred or not ref:
        return 0.0
    overlap = len(pred & ref)
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


class ScienceLegacyReactAgent(ChatAgent):
    @sandbox_run_scope
    async def run(self, ctx: ChatContext) -> Result:
        # The legacy harness reads these values when constructing its OpenAI
        # client. Bind per instance so concurrent rollouts do not race through
        # process-global OPENAI_API_BASE/API_KEY.
        sample = ctx.label if isinstance(ctx.label, dict) else {}
        reference = _text(sample.get("answer", "") if sample else ctx.label)
        data_type = sample.get("data_type", "science_qa")
        if data_type not in {"science_qa", "bixbench"}:
            raise ValueError(f"Unsupported science data_type: {data_type}")
        rule = sample.get("judge", {}) if data_type == "bixbench" else {}
        numeric = sample.get("judge", {})
        if sample.get("source") == "SciBench" and numeric.get("type") != "numeric":
            raise ValueError("SciBench requires a typed numeric judge; regenerate the dataset")
        if numeric.get("type") == "numeric":
            required = {"value", "unit", "dimension", "scale", "relative_tolerance", "absolute_tolerance"}
            if not required <= numeric.keys():
                raise ValueError("Incomplete numeric judge rule")
        if data_type == "bixbench":
            if os.environ.get("PYTHON_SESSION_BACKEND") != "gateway_sandbox":
                raise ValueError("BixBench requires PYTHON_SESSION_BACKEND=gateway_sandbox")
            if not sample.get("input_files"):
                raise ValueError("BixBench requires input_files")
            if rule.get("type") not in {"range", "exact", "p_value_upper_bound", "llm"}:
                raise ValueError("BixBench requires an explicit supported judge type")
        model_path = os.environ.get("SCIENCE_AGENT_MODEL_PATH", ctx.model_name)
        llm_cfg = {
            "model": model_path,
            "served_model_name": ctx.model_name,
            "model_type": "qwen_dashscope",
            "generate_cfg": {
                "max_input_tokens": int(os.environ.get("SCIENCE_MAX_INPUT_TOKENS", "320000")),
                "max_retries": int(os.environ.get("SCIENCE_MAX_RETRIES", "3")),
                "temperature": float(getattr(ctx.sampling_params, "temperature", 1.0)),
                "top_p": float(getattr(ctx.sampling_params, "top_p", 0.95)),
                "presence_penalty": 0.0,
            },
        }
        requested_tools = [
            item.strip()
            for item in os.environ.get("SCIENCE_AGENT_TOOLS", "search,visit,python,google_scholar").split(",")
            if item.strip()
        ]
        agent = MultiTurnReactAgent(llm=llm_cfg, function_list=requested_tools)
        agent._get_api_base = lambda: ctx.base_url
        agent._get_api_key = lambda: ctx.api_key
        agent._molt_append_finalization = True
        if data_type == "bixbench":
            original_finalization = agent._build_forced_finalization_user_message

            def bixbench_finalization(question, reason):
                message = original_finalization(question, reason)
                message["content"] += (
                    "\nFor this data-analysis task, place explanations and citations before the final answer block. "
                    "End with <answer>\nFinal Answer:\n\\boxed{your single final value, ratio, category, or brief conclusion}\n</answer>. "
                    "Replace the placeholder with the computed answer; do not put reasoning in the box."
                )
                return message

            agent._build_forced_finalization_user_message = bixbench_finalization
        task = {
            "item": {
                "id": os.environ.get("SCIENCE_ITEM_ID", "molt-science"),
                "question": ctx.prompt,
                "answer": reference,
                "messages": list(ctx.messages),
                "dataset_base_dir": os.environ.get("SCIENCE_DATASET_BASE_DIR", str(SCIENCE_AGENT_ROOT)),
                "source": sample.get("source", "Nemotron-RL-Science-v1"),
            },
            "planning_port": None,
            "tool_artifact_dir": os.environ.get("SCIENCE_TOOL_ARTIFACT_DIR", ""),
        }
        if sample.get("id") or sample.get("question_id"):
            task["item"]["id"] = str(sample.get("id") or sample["question_id"])
        task["item"].update({k: v for k, v in sample.items() if k not in task["item"]})
        if data_type == "bixbench":
            # Uploads use absolute paths; Python runs in /workspace and permits relative paths.
            task["item"]["question"] = task["item"]["question"].replace("/workspace/bixbench/", "bixbench/")
            task["item"]["messages"] = [
                dict(message, content=message["content"].replace("/workspace/bixbench/", "bixbench/"))
                if isinstance(message.get("content"), str) else message
                for message in task["item"]["messages"]
            ]
        # Keep preparation and tool execution in the same scoped thread; cancellation
        # must not delete the Sandbox while an upload is still in progress.
        def run_prepared():
            policy_env = dict(os.environ)
            if "_science_train_site_blocklist" in sample:
                policy_env["SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST"] = str(int(sample["_science_train_site_blocklist"]))
            with guard_context_scope(capture_guard_context(policy_env)):
                if training_site_blocklist_enabled():
                    system_prompt = agent._build_system_prompt() + "\n\n" + SITE_BLOCK_MESSAGE
                    agent._build_system_prompt = lambda: system_prompt
                if data_type == "bixbench":
                    shared_sandbox_run().prepare_input_files(sample["input_files"])
                return agent._run(task, ctx.model_name)

        agent_task = asyncio.create_task(asyncio.to_thread(run_prepared))
        try:
            result = await asyncio.shield(agent_task)
        except asyncio.CancelledError:
            # The tool thread must finish before the outer scope deletes its Sandbox.
            try:
                await agent_task
            finally:
                raise asyncio.CancelledError
        raw_prediction = _text(result.get("prediction") if isinstance(result, dict) else result)
        amo_protocol = os.environ.get("SCIENCE_AGENT_EVAL_BENCHMARK", "") in {"amobench", "imo_answerbench"}
        fso_protocol = os.environ.get("SCIENCE_AGENT_EVAL_BENCHMARK", "") == "fso"
        next_protocol = os.environ.get("SCIENCE_AGENT_NEXT_HLE_EVAL_PROTOCOL", "0").lower() in {"1", "true", "yes"}
        if data_type == "bixbench":
            next_protocol = True
        prediction = _extract_hle_candidate(raw_prediction) if next_protocol else raw_prediction
        if os.environ.get("SCIENCE_AGENT_EVAL_BENCHMARK", "") == "cmt_benchmark":
            prediction = raw_prediction.rsplit("</think>", 1)[-1].strip()
            next_protocol = True
        if amo_protocol:
            prediction = raw_prediction.rsplit("</think>", 1)[-1].strip()
            for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
                prediction = prediction.replace(token, "")
            spans = find_boxed_spans(prediction)
            if spans:
                prediction = "\n".join(span.canonical for span in spans)
            next_protocol = True
        if fso_protocol:
            # Keep the complete final response: labels and units outside boxes can
            # disambiguate multiple requested quantities. Never use HLE's last-box selector.
            prediction = raw_prediction.rsplit("</think>", 1)[-1].strip()
            for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
                prediction = prediction.replace(token, "")
            next_protocol = True
        if prediction.strip().casefold() in {"your answer", "your final answer"}:
            prediction = ""
        prediction_missing = isinstance(result, dict) and "prediction" not in result
        prediction_empty = not prediction.strip()
        truncated = bool(result.get("truncated")) if isinstance(result, dict) else False
        generation_truncated = bool(result.get("generation_truncated", truncated)) if isinstance(result, dict) else False
        budget_exhausted = bool(result.get("trajectory_budget_exhausted")) if isinstance(result, dict) else False
        truncated = truncated or generation_truncated or budget_exhausted
        termination = result.get("termination", "") if isinstance(result, dict) else ""
        if budget_exhausted and prediction_empty:
            termination = "trajectory budget exhausted without valid final answer"
        truncation_info = {
            "science_data_type": data_type,
            "science_input_files": torch.tensor(float(len(sample.get("input_files", []))) if data_type == "bixbench" else 0.0, dtype=torch.float32),
            "science_input_bytes": torch.tensor(float(sum(f["bytes"] for f in sample.get("input_files", []))) if data_type == "bixbench" else 0.0, dtype=torch.float32),
            "science_generation_truncated": torch.tensor(float(generation_truncated), dtype=torch.float32),
            "science_trajectory_budget_exhausted": torch.tensor(float(budget_exhausted), dtype=torch.float32),
            "science_final_answer_valid": torch.tensor(float(not prediction_empty), dtype=torch.float32),
        }
        if prediction_empty:
            # An empty candidate is unanswerable. Sending the reference to the
            # judge with an empty candidate can produce false positives.
            return Result(
                truncated=truncated,
                reward=torch.tensor(0.0, dtype=torch.float32),
                score=torch.tensor(0.0, dtype=torch.float32),
                info={
                    **truncation_info,
                    "science_judge_score": torch.tensor(0.0, dtype=torch.float32),
                    "science_judge_valid": torch.tensor(0.0, dtype=torch.float32),
                    "science_judge_skipped_empty": torch.tensor(1.0, dtype=torch.float32),
                    "science_prediction_chars": torch.tensor(0.0, dtype=torch.float32),
                    "science_prediction_missing": torch.tensor(float(prediction_missing), dtype=torch.float32),
                    "science_prediction_empty": torch.tensor(1.0, dtype=torch.float32),
                    "science_tool_calls": torch.tensor(float(sum(
                        len(message.get("tool_calls") or [])
                        for message in (result.get("messages", []) if isinstance(result, dict) else [])
                        if isinstance(message, dict)
                    )), dtype=torch.float32),
                    "science_termination": termination,
                    "science_prediction": "",
                    "science_messages": json.dumps(result.get("messages", []) if isinstance(result, dict) else [], ensure_ascii=False, default=str),
                },
            )
        if numeric.get("type") == "numeric":
            spans = find_boxed_spans(prediction)
            candidate = spans[0].content if len(spans) == 1 else prediction
            grade = compare_numeric(candidate, numeric)
            if grade["correct"] is not None:
                reward = float(grade["correct"])
                return Result(truncated=truncated, reward=torch.tensor(reward, dtype=torch.float32),
                    score=torch.tensor(reward, dtype=torch.float32), info={
                        **truncation_info,
                        "science_reward_mode": "programmatic",
                        "science_judge_backend": "local:numeric",
                        "science_judge_valid": torch.tensor(float(grade["correct"] is not None), dtype=torch.float32),
                        "science_judge_score": torch.tensor(reward, dtype=torch.float32),
                        "science_judge_reason": grade["reason"],
                        "science_numeric_comparison": json.dumps(grade),
                        "science_prediction": prediction,
                        "science_prediction_chars": torch.tensor(float(len(prediction)), dtype=torch.float32),
                        "science_prediction_empty": torch.tensor(0.0, dtype=torch.float32),
                        "science_messages": json.dumps(result.get("messages", []), ensure_ascii=False, default=str),
                        "science_termination": termination,
                    })
            truncation_info.update({
                "science_numeric_fallback": torch.tensor(1.0, dtype=torch.float32),
                "science_numeric_comparison": json.dumps(grade),
            })
        if data_type == "bixbench" and rule["type"] != "llm":
            spans = find_boxed_spans(prediction)
            candidate = spans[0].content if len(spans) == 1 else prediction
            values = []
            for value in (candidate, reference):
                text = value.strip().casefold().replace("−", "-").replace(r"\%", "%")
                for unit in rule.get("unit_suffixes", []):
                    if text.endswith(unit.casefold()):
                        text = text[:-len(unit)].rstrip().removesuffix(r"\,").removesuffix(r"\;").rstrip()
                        break
                text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
                number_text = re.sub(r"^(?:p\s*)?(?:<=|=|<|≤)?\s*", "", text)
                try:
                    number = Decimal(number_text.removesuffix("%"))
                    if not number.is_finite():
                        number = None
                except InvalidOperation:
                    number = None
                values.append((text, number))
            text, number = values[0]
            correct = False
            if rule["type"] == "range" and number is not None:
                correct = not re.search(r"[<>=≤≥]", text) and Decimal(rule["min"]) <= number <= Decimal(rule["max"])
            elif rule["type"] == "p_value_upper_bound" and number is not None:
                correct = not re.search(r"[>≥]", text) and Decimal(0) <= number <= Decimal(rule["max"])
            elif rule["type"] == "exact":
                expected, expected_number = values[1]
                correct = (text == expected or (number is not None and expected_number is not None
                    and not re.search(r"[<>=≤≥]", text) and number == expected_number
                    and text.endswith("%") == expected.endswith("%")))
            reward = float(correct)
            return Result(truncated=truncated, reward=torch.tensor(reward, dtype=torch.float32),
                score=torch.tensor(reward, dtype=torch.float32), info={
                    **truncation_info,
                    "science_reward_mode": "programmatic",
                    "science_judge_backend": "local:" + rule["type"],
                    "science_judge_score": torch.tensor(reward, dtype=torch.float32),
                    "science_judge_valid": torch.tensor(1.0, dtype=torch.float32),
                    "science_prediction": prediction,
                    "science_prediction_chars": torch.tensor(float(len(prediction)), dtype=torch.float32),
                    "science_prediction_empty": torch.tensor(0.0, dtype=torch.float32),
                    "science_tool_calls": torch.tensor(float(sum(len(m.get("tool_calls") or [])
                        for m in result.get("messages", []) if isinstance(m, dict))), dtype=torch.float32),
                    "science_messages": json.dumps(result.get("messages", []), ensure_ascii=False, default=str),
                    "science_termination": termination,
                })
        reward_mode = os.environ.get("SCIENCE_AGENT_REWARD_MODE", "judge").strip().lower() if data_type == "science_qa" and numeric.get("type") != "numeric" else "judge"
        if reward_mode == "f1":
            f1 = _token_f1(prediction, reference)
            logger.warning(
                "Science reward mode=f1; remote judge bypassed prediction_chars=%d reference_chars=%d f1=%.6f",
                len(prediction), len(reference), f1,
            )
            return Result(
                truncated=truncated,
                reward=torch.tensor(f1, dtype=torch.float32),
                score=torch.tensor(f1, dtype=torch.float32),
                info={
                    **truncation_info,
                    "science_reward_mode": "f1",
                    "science_f1": torch.tensor(f1, dtype=torch.float32),
                    "science_judge_score": torch.tensor(f1, dtype=torch.float32),
                    "science_judge_valid": torch.tensor(0.0, dtype=torch.float32),
                    "science_judge_model": "disabled:f1",
                    "science_judge_error": "",
                    "science_judge_response": "",
                    "science_judge_finish_reason": "",
                    "science_judge_content_chars": torch.tensor(0.0, dtype=torch.float32),
                    "science_judge_reason": "local token-set F1",
                    "science_prediction_chars": torch.tensor(float(len(prediction)), dtype=torch.float32),
                    "science_prediction_missing": torch.tensor(float(prediction_missing), dtype=torch.float32),
                    "science_prediction_empty": torch.tensor(float(prediction_empty), dtype=torch.float32),
                    "science_tool_calls": torch.tensor(float(sum(
                        len(message.get("tool_calls") or [])
                        for message in (result.get("messages", []) if isinstance(result, dict) else [])
                        if isinstance(message, dict)
                    )), dtype=torch.float32),
                    "science_termination": termination,
                    "science_prediction": prediction,
                    "science_messages": json.dumps(result.get("messages", []) if isinstance(result, dict) else [], ensure_ascii=False, default=str),
                },
            )
        if numeric.get("type") == "numeric":
            next_protocol = True
            judge_system_prompt = "You are a strict grader for numerical science answers."
            judge_user_prompt = (
                "Grade the candidate's final answer using the numeric rule below. "
                "The rule's value and absolute tolerance are in canonical units; bare candidate numbers "
                "use the declared output unit and scale. Convert explicit units before comparing. "
                "Accept only a finite scalar with matching dimensions and error <= "
                "max(absolute_tolerance, abs(value) * relative_tolerance). "
                "Accept equivalent expressions and harmless formatting. Ambiguous alternatives, "
                "missing answers, and answers that do not determine a scalar are incorrect. "
                "Do not solve the problem on the candidate's behalf.\n\n"
                f"Problem:\n{ctx.prompt}\n\nReference answer:\n{reference}\n\n"
                f"Numeric rule:\n{json.dumps(numeric, ensure_ascii=False)}\n\n"
                f"Candidate answer:\n{prediction}\n\n"
                'Return only valid JSON: {"correct": true/false, "reason": "brief explanation"}.'
            )
        elif amo_protocol:
            judge_system_prompt = "You are a strict grader for mathematical competition answers."
            judge_user_prompt = (
                "You are grading an attempted answer to a mathematical competition problem.\n"
                "The reference answer may be a list of acceptable answers. Mark correct only when the attempted "
                "final answer is mathematically equivalent to a reference answer. Ignore harmless formatting "
                "such as \\boxed{...}, surrounding prose, or equivalent LaTeX formatting. "
                "Leading zeros are harmless but a different value is incorrect.\n"
                f"Problem:\n{ctx.prompt}\n\nReference answer:\n{reference}\n\n"
                f"Attempted extracted answer:\n{prediction}\n\n"
                'Return only valid JSON: {"correct": true/false, "reason": "brief explanation"}.'
            )
        elif fso_protocol:
            judge_system_prompt = "You are a strict but fair grader for science olympiad problems."
            judge_user_prompt = (
                "Evaluate the attempted final answer against the reference answer. "
                "Mark correct only if it fully matches or is equivalent to the reference. "
                "Accept equivalent algebraic expressions, compound names or formulas, and unit conversions. "
                "Accept numerical rounding to the precision of the reference "
                "(for example, 6.69 is equivalent to 6.7). "
                "For multiple requested answers, check every part and its correspondence to the question.\n\n"
                f"Problem:\n{ctx.prompt}\n\nReference answer:\n{reference}\n\n"
                f"Attempted answer:\n{prediction}\n\n"
                'Return only valid JSON: {"correct": true/false, "reason": "brief explanation"}.'
            )
        elif next_protocol:
            judge_system_prompt = ("You are a strict grader for problems across all academic disciplines. Given a problem and a candidate solution, decide whether the candidate answer is correct. Be strict: the final answer must match the ground truth (allow equivalent forms).")
            judge_user_prompt = ("You will output ONLY valid JSON with this schema:\n{\"correct\": true/false, \"reason\": \"one-sentence reason\"}\n\n" f"Problem:\n{ctx.prompt}\n\nCandidate answer (model output):\n{prediction}\n\nGround truth answer:\n{reference}\n")
        if next_protocol or amo_protocol or fso_protocol:
            judge_messages = [
                {"role": "system", "content": judge_system_prompt},
                {"role": "user", "content": judge_user_prompt},
            ]
        else:
            judge_messages = science_answer_judge_messages(ctx.prompt, prediction, reference)
        grade = await judge_answer(judge_messages, require_score=not next_protocol)
        judge_result = grade["judge_result"]
        # -1 means ungraded: training rejects it; evaluation counts it as zero.
        reward = float(judge_result["score"]) if judge_result is not None else -1.0
        tool_calls = sum(
            len(message.get("tool_calls") or [])
            for message in (result.get("messages", []) if isinstance(result, dict) else [])
            if isinstance(message, dict)
        )
        return Result(
            truncated=truncated,
            reward=torch.tensor(reward, dtype=torch.float32),
            score=torch.tensor(reward, dtype=torch.float32),
            info={
                **truncation_info,
                "science_judge_score": torch.tensor(reward, dtype=torch.float32),
                "science_judge_valid": torch.tensor(float(judge_result is not None), dtype=torch.float32),
                "science_judge_model": grade["judge_model"],
                "science_judge_name": grade["judge_name"],
                "science_judge_chain_index": torch.tensor(float(grade["judge_index"]), dtype=torch.float32),
                "science_judge_history": json.dumps(grade["history"], ensure_ascii=False),
                "science_judge_backend": grade["judge_backend"],
                "science_judge_direct_fallback": torch.tensor(float(grade["direct"]), dtype=torch.float32),
                "science_judge_primary_error": grade["judge_primary_error"],
                "science_judge_attempts": torch.tensor(float(grade["judge_attempts"]), dtype=torch.float32),
                "science_judge_thinking_fallbacks": torch.tensor(float(grade["judge_thinking_fallbacks"]), dtype=torch.float32),
                "science_judge_sandbox_restarts": torch.tensor(float(grade["sandbox_restarts"]), dtype=torch.float32),
                "science_judge_error": grade["judge_error"],
                "science_judge_response": grade["judge_response_summary"],
                "science_judge_finish_reason": grade["judge_finish_reason"],
                "science_judge_content_chars": torch.tensor(float(grade["judge_content_chars"]), dtype=torch.float32),
                "science_judge_reason": str((judge_result or {}).get("reason", "")),
                "science_prediction_chars": torch.tensor(float(len(prediction)), dtype=torch.float32),
                "science_prediction_missing": torch.tensor(float(prediction_missing), dtype=torch.float32),
                "science_prediction_empty": torch.tensor(float(prediction_empty), dtype=torch.float32),
                "science_tool_calls": torch.tensor(float(tool_calls), dtype=torch.float32),
                "science_termination": termination,
                "science_prediction": prediction,
                "science_messages": json.dumps(result.get("messages", []) if isinstance(result, dict) else [], ensure_ascii=False, default=str),
            },
        )


class AgentRunner(ChatAgentRunner):
    def __init__(self):
        super().__init__(ScienceLegacyReactAgent)
