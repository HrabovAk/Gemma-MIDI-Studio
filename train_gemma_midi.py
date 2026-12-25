from __future__ import annotations

import argparse
from pathlib import Path

# Важливо: unsloth повинен імпортуватися до trl / transformers / peft
from unsloth import FastModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA-донавчання Gemma 3 на текстовому MIDI (Parquet)")
    parser.add_argument("--data-dir", type=Path, default=Path("./data_piano"))
    parser.add_argument("--output-dir", type=Path, default=Path("./gemma3_midi_lora"))
    parser.add_argument(
        "--model-name",
        type=str,
        default="unsloth/gemma-3-4b-it-unsloth-bnb-4bit",
        help="Наприклад: unsloth/gemma-3-4b-it-unsloth-bnb-4bit або unsloth/gemma-3-12b-it-unsloth-bnb-4bit",
    )
    parser.add_argument("--max-seq-length", type=int, default=3072)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8, help="Ефективний batch = batch_size * grad_accum (16)")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    train_file = args.data_dir / "train.parquet"
    val_file = args.data_dir / "val.parquet"
    if not train_file.exists():
        raise FileNotFoundError(f"Не знайдено {train_file}")

    print(f"1/4 Завантаження моделі {args.model_name}...")
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        load_in_8bit=False,
        full_finetuning=False,
    )

    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,     # Навчаємо лише текстову частину Gemma 3
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_r,
        lora_dropout=0.0,
        bias="none",
        use_rslora=True,
        random_state=args.seed,
    )

    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

    print("2/4 Завантаження і форматування Parquet-датасета...")
    data_files = {"train": str(train_file)}
    has_val = val_file.exists()
    if has_val:
        data_files["val"] = str(val_file)

    raw_ds = load_dataset("parquet", data_files=data_files)

    def format_chat(batch: dict) -> dict:
        texts = [
            tokenizer.apply_chat_template(
                convo,
                tokenize=False,
                add_generation_prompt=False,
            ).removeprefix("<bos>")  # токенізатор сам додасть <bos> при навчанні
            for convo in batch["messages"]
        ]
        return {"text": texts}

    train_ds = raw_ds["train"].map(format_chat, batched=True, num_proc=2)
    val_ds = raw_ds["val"].map(format_chat, batched=True, num_proc=2) if has_val else None

    print(f"Train прикладів: {len(train_ds)} | Val прикладів: {len(val_ds) if val_ds else 0}")

    use_bf16 = is_bfloat16_supported()
    training_args = SFTConfig(
        output_dir=str(args.output_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=0.01,
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=10,
        eval_strategy="steps" if has_val else "no",
        eval_steps=args.eval_steps if has_val else None,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        packing=False,  # обов'язково False при train_on_responses_only
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=2,
        seed=args.seed,
        report_to="none",  # замінити на "wandb" для графіків
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=training_args,
    )

    # Рахуємо loss виключно на відповіді моделі (MIDI-нотах)
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
    )

    print("3/4 Запуск навчання...")
    stats = trainer.train()
    print(f"Навчання завершено. Train loss: {stats.training_loss:.4f}")

    print(f"4/4 Збереження LoRA-адаптера в {args.output_dir}...")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print("Готово!")


if __name__ == "__main__":
    main()