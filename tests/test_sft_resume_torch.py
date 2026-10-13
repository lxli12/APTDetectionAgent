# 回归测试：微型真实优化器下的 SFT 断点恢复。
"""SFT control-flow regression: tiny real Torch optimizer, mocked HF/PEFT I/O.

This is a unit test, not a Qwen/LoRA compatibility or training experiment.
"""

from tests.fixtures import fixture_review_fields

import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch


# 用真实微型 Torch 优化器检验 SFT 断点恢复流程。
@unittest.skipUnless(
    importlib.util.find_spec("torch"), "Torch required for tiny optimizer resume test"
)
class TinySFTResume(unittest.TestCase):
    # 验证在新目录恢复 SFT 不发布较早优化器代际。
    def test_resume_new_output_never_publishes_earlier_optimizer_generation(self):
        import torch
        import torch.nn.functional as F
        from storage import canonical, file_hash
        from learning.sft import train
        from learning.sft import publish_checkpoint, verify_checkpoint

        # 提供含嵌入层与输出层的可训练微型模型。
        class TinyModel(torch.nn.Module):
            forward_calls = 0

            # 初始化 TinyModel 的依赖与内部状态。
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(8, 4)
                self.head = torch.nn.Linear(4, 8)
                self.config = types.SimpleNamespace(use_cache=True)

            # 返回模型权重所在设备。
            @property
            def device(self):
                return self.embedding.weight.device

            # 提供训练器需要的梯度检查点兼容接口。
            def gradient_checkpointing_enable(self):
                pass

            # 提供训练器需要的输入梯度兼容接口。
            def enable_input_require_grads(self):
                pass

            # 计算移位令牌交叉熵并累计前向调用次数。
            def forward(self, input_ids, attention_mask, labels):
                TinyModel.forward_calls += 1
                logits = self.head(self.embedding(input_ids))
                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, 8),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                return types.SimpleNamespace(loss=loss)

            # 将微型模型状态写入测试权重文件。
            def save_pretrained(self, path):
                torch.save(self.state_dict(), Path(path) / "tiny_model.pt")

        # 提供固定模板与小词表编码的测试分词器。
        class Tokenizer:
            eos_token = "!"

            # 返回固定训练提示前缀。
            def apply_chat_template(self, messages, **kwargs):
                return "prompt:"

            # 将字符映射到微型模型词表中的令牌。
            def encode(self, text, **kwargs):
                return [ord(c) % 7 + 1 for c in text]

            # 保存测试分词器的标识文件。
            def save_pretrained(self, path):
                (Path(path) / "tokenizer.json").write_text('{"unit_test":true}')

        # 检查仅本地加载约束并构造微型基础模型。
        def load_base(path, **kwargs):
            self.assertTrue(kwargs["local_files_only"])
            return TinyModel()

        # 读取已保存权重以模拟可训练适配器恢复。
        def load_adapter(base, path, is_trainable):
            self.assertTrue(is_trainable)
            base.load_state_dict(
                torch.load(Path(path) / "tiny_model.pt", weights_only=True)
            )
            return base

        transformers = types.ModuleType("transformers")
        transformers.AutoModelForCausalLM = types.SimpleNamespace(
            from_pretrained=load_base
        )
        transformers.AutoTokenizer = types.SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: Tokenizer()
        )
        transformers.get_linear_schedule_with_warmup = lambda optimizer, num_warmup_steps, num_training_steps: torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: max(0, (num_training_steps - step) / num_training_steps),
        )
        peft = types.ModuleType("peft")
        peft.LoraConfig = lambda **kwargs: kwargs
        peft.get_peft_model = lambda model, config: model
        peft.PeftModel = types.SimpleNamespace(from_pretrained=load_adapter)

        # 表示检查点提交后故意中断的测试异常。
        class SimulatedCrash(RuntimeError):
            pass

        # 在第三个优化器代际提交后抛出模拟崩溃。
        def crash_after_third_commit(output, step, identity, save):
            checkpoint = publish_checkpoint(output, step, identity, save)
            if step == 3:
                raise SimulatedCrash(
                    "third optimizer generation committed before process interruption"
                )
            return checkpoint

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict("sys.modules", {"transformers": transformers, "peft": peft}),
        ):
            root = Path(temporary)
            base = root / "base"
            base.mkdir()
            (base / "fixture_identity.json").write_text('{"unit_test_base":true}')
            dataset = root / "decisions.jsonl"
            samples = [
                {
                    "verified": True,
                    "knowledge_manifest_hash": "sha256:fixture-knowledge",
                    "messages": [],
                    "target": {"choice": i},
                    "weight": 1,
                    "primary_type": "monitor_benign",
                    "task_family_id": "family",
                    "trajectory_id": "trajectory",
                }
                for i in range(32)
            ]
            dataset.write_text("".join(canonical(s) + "\n" for s in samples))
            corpus = root / "corpus.json"
            corpus.write_text(
                json.dumps(
                    {
                        **fixture_review_fields(),
                        "complete": True,
                        "all_programmatically_verified": True,
                        "knowledge_manifest_hash": "sha256:fixture-knowledge",
                        "split_roles": ["agent_train"],
                        "decisions_hash": file_hash(dataset),
                    }
                )
            )
            config = {
                "knowledge_manifest_hash": "sha256:fixture-knowledge",
                "epochs": 2,
                "learning_rate": 5e-6,
                "base_model": "Qwen/Qwen3-8B",
                "seed": 19,
                "dataset": str(dataset),
                "corpus_manifest": str(corpus),
                "model_path": str(base),
                "device": "cpu",
                "lora_rank": 2,
                "lora_alpha": 2,
                "target_modules": ["head"],
                "checkpoint_interval": 1,
            }
            uninterrupted = root / "uninterrupted"
            train({**config, "output": str(uninterrupted)})
            interrupted = root / "interrupted"
            with patch(
                "learning.sft.publish_checkpoint",
                side_effect=crash_after_third_commit,
            ):
                with self.assertRaises(SimulatedCrash):
                    train({**config, "output": str(interrupted)})
            identity = json.loads((interrupted / "training_identity.json").read_text())
            latest, manifest = verify_checkpoint(
                interrupted / "recovery.json", identity
            )
            self.assertEqual(manifest["step"], 3)
            saved = torch.load(latest / "optimizer_state.pt", weights_only=False)
            self.assertEqual(saved["step"], 3)
            self.assertTrue(
                all(
                    int(state["step"]) == 3
                    for state in saved["optimizer"]["state"].values()
                )
            )
            resumed = root / "resumed"
            TinyModel.forward_calls = 0
            train(
                {
                    **config,
                    "output": str(resumed),
                    "resume_from": str(interrupted / "recovery.json"),
                }
            )
            self.assertEqual(TinyModel.forward_calls, 16)
            self.assertEqual(
                [p.name for p in (resumed / "checkpoints").glob("step-*")],
                ["step-00000004"],
            )
            final = Path(
                json.loads((resumed / "training/summary.json").read_text())[
                    "checkpoint_path"
                ]
            )
            self.assertEqual(
                final, (resumed / "checkpoints" / "step-00000004").resolve()
            )
            report = json.loads((resumed / "training/summary.json").read_text())
            self.assertEqual(report["checkpoint_path"], str(final))
            self.assertEqual(report["optimization_steps"], 4)
            final_state = torch.load(final / "optimizer_state.pt", weights_only=False)
            self.assertEqual(final_state["step"], 4)
            self.assertTrue(
                all(
                    int(state["step"]) == 4
                    for state in final_state["optimizer"]["state"].values()
                )
            )
            expected = torch.load(
                Path(
                    json.loads((uninterrupted / "training/summary.json").read_text())[
                        "checkpoint_path"
                    ]
                )
                / "tiny_model.pt",
                weights_only=True,
            )
            actual = torch.load(final / "tiny_model.pt", weights_only=True)
            initial = torch.load(
                uninterrupted / "checkpoints" / "step-00000000" / "tiny_model.pt",
                weights_only=True,
            )
            self.assertTrue(any(not torch.equal(actual[k], initial[k]) for k in actual))
            for name in expected:
                torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
            # Resuming an already-complete generation in another output must not
            # publish any older epoch checkpoint at all.
            completed = root / "completed"
            TinyModel.forward_calls = 0
            train(
                {
                    **config,
                    "output": str(completed),
                    "resume_from": str(resumed / "recovery.json"),
                }
            )
            self.assertEqual(TinyModel.forward_calls, 0)
            self.assertFalse((completed / "checkpoints").exists())
            self.assertEqual(
                Path(
                    json.loads((completed / "training/summary.json").read_text())[
                        "checkpoint_path"
                    ]
                ),
                final,
            )


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()
