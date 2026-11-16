from pathlib import Path

import torch

"""VLM의 실험 B/C/D 학습과 체크포인트 저장을 담당한다.

실험 A는 학습하지 않는 기준 모델이므로 이 함수 대신 평가 코드에서만 사용한다.
모델 생성과 C/D용 LoRA 부착은 호출부(main.py)에서 먼저 수행한다.
"""

def train_model(vlm, train_loader, device, config):
    """설정 파일에 따라 Projector 또는 LoRA 어댑터를 학습하고 저장한다.

    B: Projector 학습 / C: LoRA만 학습 / D: Projector와 LoRA 공동 학습.
    사전학습 Vision Encoder와 Qwen3 기본 가중치는 모든 실험에서 동결한다.
    """
    mode = config["experiment"]["mode"]
    settings = config["training"]

    # 학습 가능한 파라미터를 실험별로 설정한 뒤, 모듈별 학습률을 분리한다.
    configure_training(vlm, mode)
    projector_params = [p for p in vlm.projector.parameters() if p.requires_grad]
    lora_params = [p for p in vlm.language_model.parameters() if p.requires_grad]
    param_groups = []

    if projector_params:
        param_groups.append({
            "params": projector_params,
            "lr": settings["projector_lr"],
        })
    if lora_params:
        param_groups.append({
            "params": lora_params,
            "lr": settings["lora_lr"],
        })
    if not param_groups:
        raise ValueError("학습할 파라미터가 없습니다. (실험 A는 학습하지 않습니다.)")

    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=settings["weight_decay"],
    )
    trainable_params = [p for group in param_groups for p in group["params"]]

    # Projector/LoRA는 train 모드로 두되, 동결한 Vision Encoder는 eval 모드를 유지한다.
    vlm.train()
    vlm.vision_encoder.eval()
    if mode == "B":
        vlm.language_model.eval()

    accumulation = settings["gradient_accumulation_steps"]
    if accumulation < 1:
        raise ValueError("gradient_accumulation_steps는 1 이상이어야 합니다.")
    total_steps = len(train_loader)
    if total_steps == 0:
        raise ValueError("학습 데이터가 비어 있습니다.")

    # 주의: epoch 루프는 하나만 둔다.
    for epoch in range(settings["epochs"]):
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader):
            # DataLoader가 만든 텐서들을 모델과 동일한 장치로 옮긴다.
            batch = {k: v.to(device) for k, v in batch.items()}

            # 마지막 누적 그룹이 accumulation보다 짧을 수 있으므로 실제 크기로 나눈다.
            # 예: 10개 배치 / 누적 4회 -> (4, 4, 2) 그룹 각각의 평균 기울기 사용.
            group_start = (step // accumulation) * accumulation
            group_size = min(accumulation, total_steps - group_start)

            # Forward: 정답 토큰의 loss 계산; Backward: 활성화된 학습 파라미터로 역전파.
            loss = vlm(**batch).loss
            if step == 0:
                print("input_ids:", batch["input_ids"].device)
                print("pixel_values:", batch["pixel_values"].device)
                print(
                    "LLM:",
                    vlm.language_model.model.get_input_embeddings().weight.device,
                )
            (loss / group_size).backward()

            # 매 accumulation개 배치 또는 epoch의 마지막 배치에서 optimizer를 갱신한다.
            is_update_step = (
                (step + 1) % accumulation == 0
                or step + 1 == total_steps
            )
            if is_update_step:
                torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    settings["max_grad_norm"],
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            # 여기의 loss는 누적용으로 나누기 전의 원래 배치 loss다.
            print(
                f"Epoch {epoch + 1} "
                f"Step {step + 1}/{total_steps} "
                f"Loss {loss.item():.4f}"
            )

    # 사전학습 모델 전체가 아니라 이후 재사용할 학습 결과만 저장한다.
    checkpoint_dir = Path(config["checkpoint"]["dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if mode == "B":
        path = Path(config["checkpoint"]["baseline_b"])
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(vlm.projector.state_dict(), path)
        print("Projector saved:", path)

    elif mode == "C":
        # PEFT save_pretrained(): Qwen3 전체가 아닌 LoRA 어댑터 가중치/설정 저장.
        path = checkpoint_dir / "C_lora"
        vlm.language_model.model.save_pretrained(path)
        print("LoRA saved:", path)

    elif mode == "D":
        # D에서는 B에서 이어 학습한 Projector와 별도 LoRA 어댑터를 각각 저장한다.
        projector_path = checkpoint_dir / "D_projector.pt"
        lora_path = checkpoint_dir / "D_lora"
        torch.save(vlm.projector.state_dict(), projector_path)
        vlm.language_model.model.save_pretrained(lora_path)
        print("Projector saved:", projector_path)
        print("LoRA saved:", lora_path)


def configure_training(vlm, mode):
    """실험 모드별 requires_grad를 설정하고 학습 가능한 파라미터를 반환한다.

    C/D 모드에서는 main.py가 LoRA를 먼저 부착한 상태여야 한다.
    """
    if mode not in ("A", "B", "C", "D"):
        raise ValueError(f"Unknown experiment mode: {mode}")

    # Vision Encoder는 언제나 동결하며, Projector는 B/D에서만 활성화한다.
    vlm.vision_encoder.requires_grad_(False)
    vlm.projector.requires_grad_(mode in ("B", "D"))

    # 사전학습 Qwen3는 동결하고, LoRA A/B 저랭크 행렬만 C/D에서 학습한다.
    for name, param in vlm.language_model.named_parameters():
        is_lora = "lora_A" in name or "lora_B" in name
        param.requires_grad_(is_lora and mode in ("C", "D"))

    if mode in ("C", "D"):
        lora_trainable = [
            name for name, p in vlm.language_model.named_parameters()
            if p.requires_grad
        ]
        if not lora_trainable:
            raise RuntimeError(
                "LoRA 학습 파라미터가 없습니다. "
                "attach_lora() 실행 여부를 확인하세요."
            )
        print("Trainable LoRA tensors:", len(lora_trainable))

    return [p for p in vlm.parameters() if p.requires_grad]
