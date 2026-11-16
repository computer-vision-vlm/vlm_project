from peft import LoraConfig, TaskType, get_peft_model


# 기존 Qwen3에 PEFT 기반 LoRA 어댑터를 연결한다.
# 호출 후 language_model.model은 LoRA가 적용된 래퍼 모델로 교체된다.
def attach_lora(language_model, config):
    # 원본 Qwen3의 가중치는 유지하고 저랭크 보정 행렬을 학습한다.

    settings = config["lora"]

    # r: 저랭크 차원, alpha: LoRA 출력 스케일, dropout: 학습 시 정규화.
    # target_modules: Qwen3에서 어댑터를 삽입할 선형 계층 이름 목록.
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=settings["r"],
        lora_alpha=settings["alpha"],
        lora_dropout=settings["dropout"],
        target_modules=settings["target_modules"],
        bias="none",
    )

    # 지정한 계층에 어댑터를 붙인다. 실험별 최종 동결 여부는 train.py에서 결정한다.
    language_model.model = get_peft_model(
        language_model.model,
        lora_config
    )

    # 전체 파라미터 대비 현재 학습 가능한 파라미터 수를 출력해 설정을 확인한다.
    language_model.model.print_trainable_parameters()

    return language_model
