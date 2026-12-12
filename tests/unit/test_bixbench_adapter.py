"""Exercise typed preparation and reward routing without loading a model."""
import ast
import asyncio
import json
import logging
import os
import re
import sys
import unittest
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'harness/science-agent-sandbox'))
from science_agent.eval.answer_extraction import find_boxed_spans, select_hle_candidate
from science_agent.eval.numeric_judge import compare_numeric, numeric_rule
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'harness/science-agent-sandbox/inference'))
from tool_url_guard import (SITE_BLOCK_MESSAGE, capture_guard_context, guard_context_scope,
                            training_site_blocklist_enabled, is_value_blocked)


class BixBenchAdapterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[2] / 'examples/python/agents/science_legacy_react_sandbox.py'
        tree = ast.parse(source.read_text())
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in {'_text', '_token_f1', '_extract_hle_candidate', 'ScienceLegacyReactAgent'}]
        self.preparer = Mock()
        self.solver = Mock()
        self.solver._build_system_prompt.return_value = 'Base system prompt.'
        self.solver._build_forced_finalization_user_message.return_value = {'role': 'user', 'content': 'Base finalization.'}
        self.solver._run.return_value = {'prediction': '1.52', 'messages': []}
        self.judge = AsyncMock(return_value={
            'judge_result': {'score': 1, 'reason': 'correct'}, 'judge_model': 'mock',
            'judge_name': 'mock', 'judge_index': 0, 'history': [], 'judge_backend': 'direct',
            'direct': True, 'judge_primary_error': '', 'judge_attempts': 1,
            'judge_thinking_fallbacks': 0, 'sandbox_restarts': 0, 'judge_error': '',
            'judge_response_summary': '', 'judge_finish_reason': 'stop', 'judge_content_chars': 10})
        async def in_process(function, *args):
            return function(*args)

        scheduling = SimpleNamespace(create_task=asyncio.create_task, shield=asyncio.shield,
                                     to_thread=in_process, CancelledError=asyncio.CancelledError)
        scope = dict(asyncio=scheduling, json=json, os=os, re=re, Decimal=Decimal,
                     InvalidOperation=InvalidOperation, SCIENCE_AGENT_ROOT=source.parent,
                     logger=logging.getLogger(__name__), ChatAgent=object, ChatContext=object,
                     Result=SimpleNamespace, sandbox_run_scope=lambda f: f,
                     shared_sandbox_run=lambda: self.preparer,
                     MultiTurnReactAgent=lambda **kw: self.solver,
                     select_hle_candidate=select_hle_candidate,
                     judge_answer=self.judge, science_answer_judge_messages=lambda *a: list(a),
                     torch=SimpleNamespace(tensor=lambda n, **kw: n, float32=None),
                     find_boxed_spans=find_boxed_spans)
        scope['compare_numeric'] = compare_numeric
        scope.update(SITE_BLOCK_MESSAGE=SITE_BLOCK_MESSAGE, capture_guard_context=capture_guard_context,
                     guard_context_scope=guard_context_scope,
                     training_site_blocklist_enabled=training_site_blocklist_enabled)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), scope)
        self.agent = scope['ScienceLegacyReactAgent']()
        self.files = [{'local_path': '/data/input.csv', 'sandbox_path': '/workspace/bixbench/input.csv',
                       'sha256': 'abc', 'bytes': 10}]
        self.env = patch.dict(os.environ, {'PYTHON_SESSION_BACKEND': 'gateway_sandbox',
            'SCIENCE_AGENT_NEXT_HLE_EVAL_PROTOCOL': '0', 'SCIENCE_AGENT_REWARD_MODE': 'judge',
            'SCIENCE_AGENT_EVAL_BENCHMARK': '', 'SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST': '0',
            'AGENT_EVAL_URL_GUARD': '0'})
        self.env.start()
        self.addCleanup(self.env.stop)

    async def run_case(self, prediction, judge, reference='(1.50,1.54)', **fields):
        self.solver._run.return_value = {'prediction': prediction, 'messages': []}
        label = dict(data_type='bixbench', input_files=self.files, judge=judge, answer=reference)
        label.update(fields)
        ctx = SimpleNamespace(label=label, prompt='Compute from the supplied files.', messages=[],
                              sampling_params=SimpleNamespace(), model_name='mock', base_url='mock', api_key='test')
        return await self.agent.run(ctx)

    async def test_range_is_local_and_prepared_before_generation(self):
        rule = dict(type='range', min='1.50', max='1.54')
        for value, expected in [('1.52', 1), (r'\boxed{1.52}', 1), ('1.50', 1),
                                ('1.55', 0), ('NaN', 0), ('Infinity', 0),
                                ('1.52 or 20', 0), ('<1.52', 0), ('(1.50,1.54)', 0)]:
            with self.subTest(value=value):
                result = await self.run_case(value, rule)
                self.assertEqual(result.reward, expected)
                self.assertEqual(result.info['science_judge_backend'], 'local:range')
        self.judge.assert_not_awaited()
        self.preparer.prepare_input_files.assert_called_with(self.files)
        self.assertNotIn('1.50', self.solver._run.call_args.args[0]['item']['question'])

    async def test_first_episode_blocks_sites_and_adds_system_instruction(self):
        def solve(*args):
            self.assertIn(SITE_BLOCK_MESSAGE, self.solver._build_system_prompt())
            self.assertTrue(training_site_blocklist_enabled())
            self.assertNotIn('StackExchange', self.solver._build_system_prompt())
            self.assertTrue(is_value_blocked('https://huggingface.co/datasets/test'))
            self.assertFalse(is_value_blocked('https://physics.stackexchange.com/q/1'))
            self.assertFalse(is_value_blocked('https://arxiv.org/abs/1234'))
            return {'prediction': '1.52', 'messages': []}
        self.solver._run.side_effect = solve
        await self.run_case('1.52', {'type': 'exact'}, '1.52', _science_train_site_blocklist=True)
        self.assertFalse(training_site_blocklist_enabled())
        self.assertEqual(os.environ['SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST'], '0')

    async def test_second_episode_overrides_process_block_and_omits_instruction(self):
        def solve(*args):
            self.assertEqual(self.solver._build_system_prompt(), 'Base system prompt.')
            self.assertFalse(training_site_blocklist_enabled())
            self.assertFalse(is_value_blocked('https://huggingface.co/datasets/test'))
            return {'prediction': '1.52', 'messages': []}
        self.solver._run.side_effect = solve
        with patch.dict(os.environ, {'SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST': '1'}):
            await self.run_case('1.52', {'type': 'exact'}, '1.52', _science_train_site_blocklist=False)
            self.assertTrue(training_site_blocklist_enabled())
            self.assertEqual(os.environ['SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST'], '1')

    async def test_standard_final_block_extracted_by_real_harness(self):
        source = Path(__file__).resolve().parents[3] / 'harness/science-agent-sandbox/tests/test_terminal_answer_extraction.py'
        import runpy
        extract = runpy.run_path(str(source))['namespace']['Extractor']()._extract_terminal_answer
        raw = 'Calculation outside the block.\n<answer>\nFinal Answer:\n\\boxed{1.52}\n</answer>'
        prediction = extract(raw)
        result = await self.run_case(prediction, dict(type='range', min='1.50', max='1.54'))
        self.assertEqual(result.reward, 1)
        self.judge.assert_not_awaited()

    async def test_declared_unit_is_accepted_but_wrong_units_fail(self):
        rule = dict(type='range', min='184000', max='185000',
                    unit_suffixes=['mm²', 'mm^2', 'mm2', r'\mathrm{mm}^2', r'\text{mm}^2'])
        for value, expected in [('184500', 1), ('184500 mm²', 1),
                                (r'184500\,\mathrm{mm}^2', 1), ('184500 cm²', 0)]:
            with self.subTest(value=value):
                self.assertEqual((await self.run_case(value, rule)).reward, expected)

    async def test_bixbench_forced_finalization_keeps_single_answer_contract(self):
        await self.run_case('1.52', dict(type='range', min='1.50', max='1.54'))
        message = self.solver._build_forced_finalization_user_message('question', 'budget')
        self.assertIn('Base finalization.', message['content'])
        self.assertIn('<answer>\nFinal Answer:\n\\boxed{', message['content'])
        self.assertIn('do not put reasoning in the box', message['content'])

    async def test_legacy_bixbench_paths_are_relative_in_model_prompt(self):
        prompt = 'Read /workspace/bixbench/input.csv with Python.'
        message = {'role': 'user', 'content': prompt}
        ctx = SimpleNamespace(label={'answer': '1.52', 'data_type': 'bixbench',
            'judge': {'type': 'range', 'min': '1.50', 'max': '1.54'}, 'input_files': self.files},
            prompt=prompt, messages=[message], sampling_params=SimpleNamespace(),
            model_name='mock', base_url='mock', api_key='test')
        await self.agent.run(ctx)
        item = self.solver._run.call_args.args[0]['item']
        self.assertEqual(item['question'], 'Read bixbench/input.csv with Python.')
        self.assertEqual(item['messages'][0]['content'], item['question'])
        self.assertEqual(message['content'], prompt)
        self.preparer.prepare_input_files.assert_called_once_with(self.files)

    async def test_exact_numeric_percent_and_category(self):
        for value, reference, expected in [('4550', '4,550', 1), ('7.29e7', '7.29E+07', 1),
            ('82001', '82000', 0), ('cdkn1a', 'CDKN1A', 1), ('CDKN1A or TP53', 'CDKN1A', 0),
            ('28%', '28%', 1), ('28', '28%', 0), ('0.28', '28%', 0), ('5:1', '5:1', 1)]:
            with self.subTest(value=value, reference=reference):
                self.assertEqual((await self.run_case(value, {'type': 'exact'}, reference)).reward, expected)
        self.judge.assert_not_awaited()

    async def test_p_value_bound_rejects_weaker_claims(self):
        rule = {'type': 'p_value_upper_bound', 'max': '2.2e-16'}
        for value, expected in [('p < 2.2e-16', 1), ('p <= 2.2e-16', 1), ('1e-20', 1),
                                ('0', 1), ('p < 0.05', 0), ('> 1e-20', 0), ('-1e-20', 0)]:
            with self.subTest(value=value):
                self.assertEqual((await self.run_case(value, rule, 'p < 2.2e-16')).reward, expected)

    async def test_qualitative_question_keeps_llm_judge(self):
        result = await self.run_case('No significant interaction', {'type': 'llm'},
                                     'No significant interaction effect (OR≈1.0)')
        self.assertEqual(result.reward, 1)
        self.judge.assert_awaited_once()
        self.preparer.prepare_input_files.assert_called_once()

    async def test_legacy_missing_type_uses_existing_judge_without_upload(self):
        ctx = SimpleNamespace(label={'answer': 'gold'}, prompt='ordinary question', messages=[],
            sampling_params=SimpleNamespace(), model_name='mock', base_url='mock', api_key='test')
        self.assertEqual((await self.agent.run(ctx)).reward, 1)
        self.preparer.prepare_input_files.assert_not_called()
        self.judge.assert_awaited_once()
        self.assertEqual(self.solver._build_system_prompt(), 'Base system prompt.')
        self.assertFalse(training_site_blocklist_enabled())

    async def test_scibench_typed_rule_bypasses_api_and_converts_units(self):
        for answer, expected in [(r'\boxed{3.2}', 1), (r'\boxed{3.2\times10^{-19}\mathrm{C}}', 1),
                                 ('0.32 aC', 1), ('3.2 C', 0), ('3.2 m', 0)]:
            self.solver._run.return_value = {'prediction': answer, 'messages': []}
            ctx = SimpleNamespace(label={'source': 'SciBench', 'answer': '3.2',
                'judge': numeric_rule('3.2', '10^-19 C')}, prompt='Report in10^-19 C.',
                messages=[], sampling_params=SimpleNamespace(), model_name='mock', base_url='mock', api_key='test')
            self.assertEqual((await self.agent.run(ctx)).reward, expected)
        self.judge.assert_not_awaited()
        self.preparer.prepare_input_files.assert_not_called()

    async def test_numeric_parse_failure_uses_judge_chain_with_rule_and_diagnostics(self):
        rule = numeric_rule('3.2', '10^-19 C')
        prediction = r'The charge is \frac{32}{10} in the requested unit.'
        ctx = SimpleNamespace(label={'source': 'SciBench', 'answer': '3.2', 'judge': rule},
            prompt='Report charge in 10^-19 C.', messages=[], sampling_params=SimpleNamespace(),
            model_name='mock', base_url='mock', api_key='test')
        self.solver._run.return_value = {'prediction': prediction, 'messages': []}
        for judged, expected in [({'score': 1, 'reason': 'equivalent'}, 1),
                                 ({'score': 0, 'reason': 'incorrect'}, 0), (None, -1)]:
            with self.subTest(judged=judged):
                self.judge.return_value['judge_result'] = judged
                with patch.dict(os.environ, {'SCIENCE_AGENT_REWARD_MODE': 'f1'}):
                    result = await self.agent.run(ctx)
                self.assertEqual(result.reward, expected)
                self.assertEqual(result.info['science_judge_valid'], float(judged is not None))
                self.assertEqual(result.info['science_numeric_fallback'], 1)
                comparison = json.loads(result.info['science_numeric_comparison'])
                self.assertIsNone(comparison['correct'])
                self.assertIn('parse', comparison['reason'])
                self.assertEqual(result.info['science_prediction'], prediction)
                messages = self.judge.await_args.args[0]
                self.assertIn(ctx.prompt, messages[1]['content'])
                self.assertIn(prediction, messages[1]['content'])
                self.assertIn(json.dumps(rule, ensure_ascii=False), messages[1]['content'])
                self.assertFalse(self.judge.await_args.kwargs['require_score'])
        self.assertEqual(self.judge.await_count, 3)

    async def test_scibench_missing_rule_fails_before_generation(self):
        ctx = SimpleNamespace(label={'source': 'SciBench', 'answer': '3.2'})
        with self.assertRaisesRegex(ValueError, 'typed numeric judge'):
            await self.agent.run(ctx)
        self.solver._run.assert_not_called()

    async def test_invalid_type_missing_files_and_backend_fail_before_generation(self):
        for fields in [dict(data_type='typo'), dict(input_files=[])]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                await self.run_case('1', {'type': 'exact'}, **fields)
        with self.assertRaises(ValueError):
            await self.run_case('1', {})
        with patch.dict(os.environ, {'PYTHON_SESSION_BACKEND': 'local'}), self.assertRaises(ValueError):
            await self.run_case('1', {'type': 'exact'})
        self.solver._run.assert_not_called()

    async def test_upload_failure_does_not_become_incorrect_reward(self):
        self.preparer.prepare_input_files.side_effect = RuntimeError('checksum mismatch')
        with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
            await self.run_case('1', {'type': 'exact'})
        self.solver._run.assert_not_called()
        self.judge.assert_not_awaited()
