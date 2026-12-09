import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

SOURCE = Path(__file__).resolve().parents[2] / 'molt/trainer/rl_trainer.py'

class EpisodeCheckpointTests(unittest.TestCase):
    def test_fifo_boundary_saves_after_training_without_releasing_extra_slot(self):
        tree=ast.parse(SOURCE.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TrainingActor')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='fit')
        actor=SimpleNamespace(rollout_queue=SimpleNamespace(get=Mock(side_effect=[
            ([], {'episode':0},{},0,0),('episode_end',1),'done'])),
            rollout_slots=SimpleNamespace(put=Mock()),args=SimpleNamespace(train=SimpleNamespace(force_sync_mode=False)),
            train_step=Mock(return_value=({},99)),save_logs_and_checkpoints=Mock(),wandb_logger=None,tensorboard_logger=None)
        scope={'time':SimpleNamespace(time=lambda:0),'logger':Mock()}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(SOURCE),'exec'),scope)
        scope['fit'](actor,98)
        self.assertEqual(actor.train_step.call_count,1)
        self.assertEqual(actor.save_logs_and_checkpoints.call_args.kwargs['client_states'],
                         {'episode':1,'completed_episode':1,'global_step':99})
        self.assertEqual(actor.rollout_slots.put.call_count,1)

    def test_boundary_tag_saves_when_step_saving_disabled(self):
        tree=ast.parse(SOURCE.read_text())
        method=next(n for cls in tree.body if isinstance(cls,ast.ClassDef) for n in cls.body
                    if isinstance(n,ast.FunctionDef) and n.name=='save_logs_and_checkpoints')
        actor=SimpleNamespace(args=SimpleNamespace(logger=SimpleNamespace(logging_steps=1),ckpt=SimpleNamespace(save_steps=float('inf'))),
            wandb_logger=None,tensorboard_logger=None,best_eval_metric_key='',best_eval_metric_value=0,_latest_eval_metric_value=None,
            actor_model_group=SimpleNamespace(async_run_method=Mock(return_value=[])),critic_model_group=None)
        scope={'ray':SimpleNamespace(get=Mock())}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(SOURCE),'exec'),scope)
        scope['save_logs_and_checkpoints'](actor,99,client_states={'episode':1,'completed_episode':1})
        self.assertEqual(actor.actor_model_group.async_run_method.call_args.kwargs['tag'],'episode1_global_step99')
        scope['save_logs_and_checkpoints'](actor,101)
        self.assertEqual(actor.actor_model_group.async_run_method.call_count,1)
