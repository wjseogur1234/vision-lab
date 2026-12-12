"""독립 추론과 평가에서 같은 추론 구현을 사용한다."""

from pathlib import Path

from eval import pipeline


def run_inference_job(config: dict, repo_dir: Path) -> Path:
    """모델을 불러 분할 전체를 추론하고 실행 폴더를 반환한다."""
    # 기존 예측을 평가할 때는 모델 구현을 불러오지 않는다.
    from infer.models import load
    from infer.pipeline import measure_latency, run_dataset_inference

    return pipeline.run_inference_job(
        config,
        repo_dir,
        load_detector=load,
        run_dataset=run_dataset_inference,
        measure_latency_fn=measure_latency,
    )


def run_evaluation_job(config: dict, repo_dir: Path) -> Path:
    """기존 예측을 평가한다. 실행 폴더를 지정하지 않으면 먼저 추론한다."""
    return pipeline.run_evaluation_job(config, repo_dir, run_inference=run_inference_job)
