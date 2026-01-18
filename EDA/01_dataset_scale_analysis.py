#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
데이터셋 규모 및 구성 확인

이 스크립트는 ToTTo 데이터셋의 Train, Dev, Test 세트별 샘플 개수를 확인합니다.
데이터셋 간의 균형을 확인하고 실험 규모를 설정하는 데 도움이 됩니다.

사용 데이터:
    - totto_data/totto_train_data.jsonl
    - totto_data/totto_dev_data.jsonl
    - totto_data/unlabeled_totto_test_data.jsonl

출력 형식:
    - 각 데이터셋별 샘플 개수를 표 형태로 출력
    - 총 샘플 개수 및 비율 계산
"""

import os
import json
import csv
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.family"] = "Malgun Gothic"  # 한글 폰트 설정
plt.rcParams["axes.unicode_minus"] = False  # 마이너스 기호 깨짐 방지


def count_samples(file_path):
    """
    JSONL 파일의 샘플 개수를 카운트합니다.

    Args:
        file_path: JSONL 파일 경로

    Returns:
        int: 샘플 개수 (유효한 JSON 라인 수)
    """
    if not os.path.exists(file_path):
        return None

    count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                json.loads(line)
                count += 1
            except json.JSONDecodeError:
                continue

    return count


def main():
    """메인 함수"""
    # 데이터 파일 경로
    base_dir = "totto_data"
    files = {
        "Train": os.path.join(base_dir, "totto_train_data.jsonl"),
        "Dev": os.path.join(base_dir, "totto_dev_data.jsonl"),
        "Test": os.path.join(base_dir, "unlabeled_totto_test_data.jsonl"),
    }

    print("=" * 60)
    print("ToTTo 데이터셋 규모 및 구성 분석")
    print("=" * 60)
    print()

    results = {}
    total_samples = 0

    # 각 데이터셋의 샘플 개수 확인
    for dataset_name, file_path in files.items():
        count = count_samples(file_path)
        if count is not None:
            results[dataset_name] = count
            total_samples += count
        else:
            results[dataset_name] = "파일 없음"

    # 결과 출력
    print(f"{'데이터셋':<15} {'샘플 개수':<15} {'비율':<15}")
    print("-" * 60)

    for dataset_name, count in results.items():
        if isinstance(count, int):
            percentage = (count / total_samples * 100) if total_samples > 0 else 0
            print(f"{dataset_name:<15} {count:<15} {percentage:>6.2f}%")
        else:
            print(f"{dataset_name:<15} {count:<15} {'N/A':<15}")

    print("-" * 60)
    if total_samples > 0:
        print(f"{'총계':<15} {total_samples:<15} {'100.00%':<15}")

    print()
    print("=" * 60)
    print("분석 완료")
    print("=" * 60)

    # 결과 저장
    os.makedirs("EDA/results", exist_ok=True)

    # CSV 저장
    csv_path = "EDA/results/01_dataset_scale_analysis.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["데이터셋", "샘플 개수", "비율(%)"])
        for dataset_name, count in results.items():
            if isinstance(count, int):
                percentage = (count / total_samples * 100) if total_samples > 0 else 0
                writer.writerow([dataset_name, count, f"{percentage:.2f}"])
            else:
                writer.writerow([dataset_name, count, "N/A"])
        if total_samples > 0:
            writer.writerow(["총계", total_samples, "100.00"])
    print(f"\n결과가 저장되었습니다: {csv_path}")

    # 시각화
    if total_samples > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        datasets = []
        counts = []
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

        for i, (dataset_name, count) in enumerate(results.items()):
            if isinstance(count, int):
                datasets.append(dataset_name)
                counts.append(count)

        if datasets:
            bars = ax.bar(datasets, counts, color=colors[: len(datasets)])
            ax.set_xlabel("데이터셋", fontsize=12)
            ax.set_ylabel("샘플 개수", fontsize=12)
            ax.set_title("ToTTo 데이터셋 규모 및 구성", fontsize=14, fontweight="bold")
            ax.grid(axis="y", alpha=0.3)

            # 막대 위에 값 표시
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height,
                    f"{int(height)}",
                    ha="center",
                    va="bottom",
                )

            plt.tight_layout()
            plot_path = "EDA/results/01_dataset_scale_analysis.png"
            plt.savefig(plot_path, dpi=300, bbox_inches="tight")
            print(f"시각화가 저장되었습니다: {plot_path}")
            plt.close()


if __name__ == "__main__":
    main()
