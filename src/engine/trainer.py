import torch
from torch.nn.utils import clip_grad_norm_
from tqdm.auto import tqdm
from math import isfinite

from ..models.vlm import VLM


class Trainer:
  """
  직접 작성한 학습 루프 (HF Trainer 미사용).
  epoch마다 학습 -> 검증을 반복하고, 검증 loss 기준 early stopping과 best epoch 가중치 복원을 수행한다.
  """
  def __init__(
      self,
      model: VLM,
      optimizer,
      train_loader,
      val_loader,
      scheduler,
      device,
      max_grad_norm: float | None = 0.1,
      patience: int = 3,
      min_delta: float = 0.0,
      restore_best: bool = True,
  ):
    self.scheduler = scheduler
    self.model = model
    self.optimizer = optimizer
    self.train_loader = train_loader
    self.val_loader = val_loader
    self.device = device
    self.max_grad_norm = max_grad_norm
    self.patience = patience
    self.min_delta = min_delta
    self.restore_best = restore_best

    # requires_grad=True인 파라미터만 학습 대상이다 (B: Projector, C: LoRA, D: Projector + LoRA).
    self.trainable_parameters = [param for param in self.model.parameters() if param.requires_grad]

    if not self.trainable_parameters:
      raise ValueError("모델에 학습 가능한 파라미터가 없습니다. 모델의 파라미터를 확인하세요.")


    self.history = []
    self.best_val_loss = float("inf")
    self.best_epoch = None
    self.bad_epochs = 0
    self.early_stopped = False
    self.best_state = None  # best epoch의 학습 대상 파라미터 (CPU 사본)

  def _move_to_device(self, batch):
    """
    배치 데이터를 지정된 장치(GPU 또는 CPU)로 이동
    """
    return {k: v.to(self.device) for k, v in batch.items()}

  def _compute_loss(self, batch):
    """
    배치의 loss와, 그 loss 계산에 쓰인 정답 토큰 수를 함께 반환합니다.
    """
    if "labels" not in batch:
      raise ValueError("학습·검증 배치에는 labels가 필요합니다.")

    # LLM은 위치 t의 출력으로 t+1 토큰을 예측하므로 실제 loss에는 labels[:, 1:]만 쓰인다.
    # 그중 -100(프롬프트·패딩)이 아닌 정답 토큰만 센다.
    num_tokens = (
        batch["labels"][:, 1:] != -100
    ).sum().item()

    if num_tokens == 0:
      raise ValueError("배치에 loss를 계산할 정답 토큰이 없습니다.")

    outputs = self.model(**batch)
    loss = outputs.loss

    if loss is None:
      raise ValueError("모델이 loss를 반환하지 않았습니다.")

    if not torch.isfinite(loss).item():
      raise FloatingPointError("loss에 NaN 또는 Inf가 발생했습니다.")

    return loss, num_tokens

  def train_step(self, batch):
    """
    학습 데이터 배치마다 순전파 -> 역전파 -> 가중치 갱신을 수행
    """
    self.model.train()
    # 기울기 중복을 방지하기 위해 이전 스텝의 기울기를 초기화
    self.optimizer.zero_grad()

    # 배치 데이터를 GPU 또는 CPU로 이동
    batch = self._move_to_device(batch)

    # 모델 순전파
    loss, num_tokens = self._compute_loss(batch)

    # 역전파
    loss.backward()

    # 과도하게 큰 gradient를 방지하기 위해 gradient clipping 적용
    if self.max_grad_norm is not None:
      clip_grad_norm_(self.trainable_parameters, self.max_grad_norm, error_if_nonfinite=True)

    # 옵티마이저 스텝
    self.optimizer.step()

    # 스케줄러 스텝 (옵션)
    if self.scheduler is not None:
      self.scheduler.step()

    return loss.detach().item(), num_tokens

  def train_epochs(self, epoch):
    total_loss = 0
    total_tokens = 0

    with tqdm(
      total=len(self.train_loader),
      desc=f"Epoch {epoch + 1} [Training..]",
      dynamic_ncols=True,
    ) as progress:

      for batch in self.train_loader:
        loss, num_tokens = self.train_step(batch)

        # 정답 토큰 수를 기준으로 평균 loss 계산
        total_loss += loss * num_tokens
        total_tokens += num_tokens

        progress.update(1)
        progress.set_postfix(
            loss=f"{total_loss / total_tokens:.4f}",
            lr=f"{self.optimizer.param_groups[0]['lr']:.6f}",
            refresh=False,
        )

    if total_tokens == 0:
      raise ValueError("평가할 정답 토큰이 없습니다. 데이터셋을 확인하세요.")

    # 평균 loss 반환 (정답 토큰 수 기준)
    return total_loss / total_tokens

  @torch.no_grad()
  def val_epochs(self, epoch):
    """
    검증 데이터셋에 대해 모델 성능 평가
    """
    self.model.eval()
    total_loss = 0
    total_tokens = 0


    with tqdm(
      total=len(self.val_loader),
      desc=f"Epoch {epoch + 1} [Validation..]",
      dynamic_ncols=True,
    ) as progress:

      for batch in self.val_loader:
        batch = self._move_to_device(batch)
        loss, num_tokens = self._compute_loss(batch)

        # 정답 토큰 수를 기준으로 평균 loss 계산
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens

        progress.update(1)
        progress.set_postfix(
            loss=f"{total_loss / total_tokens:.4f}",
            refresh=False,
        )

    if total_tokens == 0:
      raise ValueError("평가할 정답 토큰이 없습니다. 데이터셋을 확인하세요.")

    # 평균 loss 반환 (정답 토큰 수 기준)
    return total_loss / total_tokens


  def _snapshot_trainable(self):
    """
    학습 대상 파라미터만 CPU에 복사합니다.
    B는 projector, C/D는 LoRA (및 projector)만 복사하므로 동결된 LLM 전체를 복사하지 않습니다.
    """
    return {
      name: param.detach().cpu().clone()
      for name, param in self.model.named_parameters()
      if param.requires_grad
    }

  def _restore_trainable(self, state):
    """
    저장해 둔 학습 대상 파라미터를 모델에 되돌립니다.
    """
    params = dict(self.model.named_parameters())
    missing = [name for name in state if name not in params]
    if missing:
      raise KeyError(f"복원할 파라미터를 모델에서 찾지 못했습니다: {missing[:3]}")

    with torch.no_grad():
      for name, value in state.items():
        params[name].copy_(value.to(device=params[name].device, dtype=params[name].dtype))

  def fit(self, epochs: int):
    """학습과 검증을 반복하고 검증 loss로 early stopping을 판단합니다."""
    if epochs < 1:
      raise ValueError("epochs는 1 이상이어야 합니다.")

    if self.early_stopped:
      raise RuntimeError("이미 early stopping으로 종료된 Trainer입니다.")

    start_epoch = len(self.history)

    # 이전 fit 호출에 이어서 학습할 수 있도록 지금까지 기록된 epoch 수에서 시작합니다.
    for epoch in range(start_epoch, start_epoch + epochs):
      # 기존 함수 내부에서 epoch + 1로 표시하므로
      # 여기서는 0부터 시작하는 epoch를 전달합니다.
      train_loss = self.train_epochs(epoch)
      val_loss = self.val_epochs(epoch)

      if not isfinite(train_loss) or not isfinite(val_loss):
        raise FloatingPointError(
          f"유효하지 않은 loss: "
          f"train_loss={train_loss}, val_loss={val_loss}"
        )

      # 이전 기준보다 min_delta를 초과해 감소하면 개선으로 인정
      improved = val_loss < self.best_val_loss - self.min_delta

      if improved:
        # 최고 기록 갱신: 기준 loss와 epoch를 바꾸고 이 시점의 학습 대상 가중치를 보관합니다.
        self.best_val_loss = val_loss
        self.best_epoch = epoch + 1
        self.bad_epochs = 0
        self.best_state = self._snapshot_trainable()
      else:
        # 개선이 없으면 횟수를 늘립니다. patience에 도달하면 아래에서 학습을 멈춥니다.
        self.bad_epochs += 1

      # 현재 학습률 및 epoch 결과 기록
      lr = self.optimizer.param_groups[0]["lr"]

      self.history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "lr": lr,
        "bad_epochs": self.bad_epochs,
        "improved": improved,
      })

      tqdm.write(
        f"Epoch {epoch + 1} | "
        f"train_loss={train_loss:.4f} | "
        f"val_loss={val_loss:.4f} | "
        f"lr={lr:.2e} | "
        f"patience={self.bad_epochs}/{self.patience}"
      )

      # 검증 loss가 patience회 연속 개선되지 않으면 과적합으로 보고 조기 종료합니다.
      if self.bad_epochs >= self.patience:
        self.early_stopped = True

        tqdm.write(
          f"Early stopping: {self.patience}회 연속 개선이 없습니다. "
          f"기준 best epoch={self.best_epoch}, "
          f"val_loss={self.best_val_loss:.4f}"
        )
        break

    # 마지막 epoch가 best가 아니면 best epoch의 가중치로 되돌립니다.
    last_epoch = self.history[-1]["epoch"]
    if self.restore_best and self.best_state is not None and last_epoch != self.best_epoch:
      self._restore_trainable(self.best_state)
      tqdm.write(
        f"best epoch {self.best_epoch} 가중치로 복원했습니다 "
        f"(val_loss={self.best_val_loss:.4f}, 마지막 epoch {last_epoch})."
      )

    return self.history


  def get_trained_model(self):
    """
    학습이 완료된 모델 반환 (restore_best=True면 best epoch 가중치가 적용된 상태)
    """
    return self.model






