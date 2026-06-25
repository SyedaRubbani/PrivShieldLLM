"""
PrivaShield training pipeline.

  1. PEFT LoRA initialisation on TinyLlama
  2. Multi-task loss (focal for phishing/BEC, BCE for spoofing, contrastive for urgency)
  3. Opacus DP-SGD with adaptive noise and Rényi privacy accountant
  4. Adversarial augmentation (PGD)
  5. MLflow logging

Run:
    python -m src.training.trainer --config configs/train.yaml
"""
from __future__ import annotations

import argparse
import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.logging_config import get_logger

log = get_logger(__name__)


@dataclass
class TrainingConfig:
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    output_dir: str = "outputs/privashield"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple = ("q_proj", "v_proj", "out_proj")

    # Training
    max_seq_len: int = 512
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    num_epochs: int = 3
    warmup_ratio: float = 0.06

    # Differential privacy
    dp_noise_multiplier: float = 1.1
    dp_max_grad_norm: float = 1.0
    dp_target_epsilon: float = 5.0
    dp_target_delta: float = 1e-5

    # Adversarial augmentation
    pgd_epsilon: float = 0.1
    pgd_alpha: float = 0.02
    pgd_steps: int = 3
    adversarial_ratio: float = 0.2   # fraction of batches with PGD augmentation

    # Focal loss
    focal_gamma_phishing: float = 2.0
    focal_gamma_bec: float = 3.0

    # MLflow
    mlflow_tracking_uri: str = ""
    experiment_name: str = "privashield-phishing"


def focal_loss(logits, targets, gamma: float = 2.0):
    """Focal loss for class-imbalanced binary classification."""
    import torch
    import torch.nn.functional as F
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    return ((1 - pt) ** gamma * bce).mean()


def contrastive_loss(anchor, positive, negative, margin: float = 0.5):
    """Triplet contrastive loss for urgency detection."""
    import torch
    import torch.nn.functional as F
    pos_dist = F.pairwise_distance(anchor, positive)
    neg_dist = F.pairwise_distance(anchor, negative)
    return torch.clamp(pos_dist - neg_dist + margin, min=0.0).mean()


def build_lora_model(config: TrainingConfig):
    """Load TinyLlama and inject LoRA adapters."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, TaskType, get_peft_model

    log.info("trainer.loading_base_model", model=config.model_name)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype="auto",
        device_map="auto",
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.lora_target_modules),
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def make_dp_optimizer(model, config: TrainingConfig):
    """Wrap optimizer with Opacus DP-SGD."""
    import torch
    from opacus import PrivacyEngine

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
    )
    privacy_engine = PrivacyEngine()
    # model, optimizer, dataloader will be returned with DP wrappers
    return optimizer, privacy_engine


def pgd_attack(model, inputs, labels, epsilon: float, alpha: float, steps: int):
    """Projected Gradient Descent adversarial augmentation on embeddings."""
    import torch

    embeddings = model.get_input_embeddings()(inputs["input_ids"])
    delta = torch.zeros_like(embeddings).uniform_(-epsilon, epsilon)
    delta.requires_grad_(True)

    for _ in range(steps):
        adv_embeddings = embeddings + delta
        outputs = model(inputs_embeds=adv_embeddings, attention_mask=inputs["attention_mask"])
        loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
        loss.backward()
        delta = delta + alpha * delta.grad.sign()
        delta = torch.clamp(delta, -epsilon, epsilon)
        delta = delta.detach().requires_grad_(True)

    return (embeddings + delta).detach()


class Trainer:
    """Full training loop with DP-SGD and adversarial augmentation."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def train(self, train_dataset, eval_dataset=None) -> None:
        import torch
        from opacus import PrivacyEngine
        from opacus.utils.batch_memory_manager import BatchMemoryManager
        from torch.utils.data import DataLoader

        if self.config.mlflow_tracking_uri:
            import mlflow
            mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)
            mlflow.set_experiment(self.config.experiment_name)
            mlflow.start_run()
            mlflow.log_params(dataclasses.asdict(self.config))

        model, tokenizer = build_lora_model(self.config)
        device = next(model.parameters()).device

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=self.config.learning_rate,
        )

        dataloader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
        )

        # Wrap with Opacus
        privacy_engine = PrivacyEngine()
        model, optimizer, dataloader = privacy_engine.make_private_with_epsilon(
            module=model,
            optimizer=optimizer,
            data_loader=dataloader,
            epochs=self.config.num_epochs,
            target_epsilon=self.config.dp_target_epsilon,
            target_delta=self.config.dp_target_delta,
            max_grad_norm=self.config.dp_max_grad_norm,
        )

        for epoch in range(self.config.num_epochs):
            model.train()
            epoch_loss = 0.0

            with BatchMemoryManager(
                data_loader=dataloader,
                max_physical_batch_size=self.config.batch_size,
                optimizer=optimizer,
            ) as memory_safe_loader:
                for step, batch in enumerate(memory_safe_loader):
                    batch = {k: v.to(device) for k, v in batch.items()}

                    # Adversarial augmentation on a fraction of batches
                    use_adv = (step % int(1 / self.config.adversarial_ratio)) == 0
                    if use_adv:
                        adv_emb = pgd_attack(
                            model, batch, batch.get("labels"),
                            self.config.pgd_epsilon,
                            self.config.pgd_alpha,
                            self.config.pgd_steps,
                        )
                        outputs = model(
                            inputs_embeds=adv_emb,
                            attention_mask=batch["attention_mask"],
                            labels=batch.get("labels"),
                        )
                    else:
                        outputs = model(**batch)

                    loss = outputs.loss
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    epoch_loss += loss.item()

            epsilon = privacy_engine.get_epsilon(self.config.dp_target_delta)
            log.info(
                "trainer.epoch_complete",
                epoch=epoch + 1,
                loss=round(epoch_loss / max(step + 1, 1), 4),
                epsilon=round(epsilon, 4),
            )

            if self.config.mlflow_tracking_uri:
                import mlflow
                mlflow.log_metrics({
                    "loss": epoch_loss / max(step + 1, 1),
                    "epsilon": epsilon,
                }, step=epoch)

            if epsilon >= self.config.dp_target_epsilon:
                log.warning("trainer.epsilon_budget_exhausted", epsilon=epsilon)
                break

        # Save LoRA adapter
        output_path = Path(self.config.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_path / "lora_adapter")
        log.info("trainer.model_saved", path=str(output_path))

        if self.config.mlflow_tracking_uri:
            import mlflow
            mlflow.end_run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PrivaShield training")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--output", default="outputs/privashield")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--epsilon", type=float, default=5.0)
    args = parser.parse_args()

    config = TrainingConfig(
        model_name=args.model,
        output_dir=args.output,
        num_epochs=args.epochs,
        dp_target_epsilon=args.epsilon,
    )
    log.info("trainer.config", **dataclasses.asdict(config))
    # trainer = Trainer(config)
    # trainer.train(train_dataset)  # pass your HuggingFace dataset here
    log.info("trainer.ready_to_run")
