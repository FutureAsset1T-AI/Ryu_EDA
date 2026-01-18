#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
하이라이트 셀(Highlighted Cells) 집중 분석

이 스크립트는 ToTTo 데이터셋에서 하이라이트된 셀들의 분포와 특성을 분석합니다.
하이라이트된 정보만을 사용하는 것이 이 과제의 핵심이므로, 이들의 분포가 매우 중요합니다.

분석 내용:
    1. 각 예제당 하이라이트된 셀의 개수 통계 (최소, 최대, 평균, 중앙값)
    2. 하이라이트된 셀의 구조적 분포:
       - 단일 행에 있는지 확인
       - 단일 열에 있는지 확인
       - 여러 행과 열에 분산되어 있는지 확인
    3. is_header=True인 하이라이트 셀의 비중

사용 데이터:
    - totto_data/totto_train_data.jsonl

출력 형식:
    - 하이라이트 셀 개수 통계
    - 구조적 분포 통계
    - 헤더 셀 비중
"""

import os
import json
import csv
import statistics
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.family"] = "Malgun Gothic"  # 한글 폰트 설정
plt.rcParams["axes.unicode_minus"] = False  # 마이너스 기호 깨짐 방지
from collections import Counter


def analyze_highlighted_cells(data_file):
    """
    하이라이트된 셀들을 분석합니다.

    Args:
        data_file: JSONL 파일 경로

    Returns:
        dict: 분석 결과
    """
    cell_counts = []
    single_cell_count = 0  # 단일 셀 (행=1, 열=1)
    single_row_count = 0  # 단일 행 (행=1, 열>1)
    single_col_count = 0  # 단일 열 (행>1, 열=1)
    multiple_rows_cols_count = 0  # 여러 행과 열 (행>1, 열>1)
    header_cell_count = 0
    total_highlighted_cells = 0

    if not os.path.exists(data_file):
        print(f"오류: {data_file} 파일을 찾을 수 없습니다.")
        return None

    with open(data_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
                table = data.get("table", [])
                highlighted_cells = data.get("highlighted_cells", [])

                if not highlighted_cells:
                    continue

                # 하이라이트 셀 개수
                cell_count = len(highlighted_cells)
                cell_counts.append(cell_count)
                total_highlighted_cells += cell_count

                # 구조적 분포 분석
                rows = set()
                cols = set()

                for cell in highlighted_cells:
                    if isinstance(cell, list) and len(cell) >= 2:
                        row_idx, col_idx = cell[0], cell[1]
                        rows.add(row_idx)
                        cols.add(col_idx)

                        # 헤더 셀 확인
                        if row_idx < len(table) and col_idx < len(table[row_idx]):
                            cell_data = table[row_idx][col_idx]
                            if cell_data.get("is_header", False):
                                header_cell_count += 1

                # 구조적 분류
                if len(rows) == 1 and len(cols) == 1:
                    # 단일 셀
                    single_cell_count += 1
                elif len(rows) == 1:
                    # 단일 행 (여러 열)
                    single_row_count += 1
                elif len(cols) == 1:
                    # 단일 열 (여러 행)
                    single_col_count += 1
                else:
                    # 여러 행과 열
                    multiple_rows_cols_count += 1

            except json.JSONDecodeError as e:
                print(f"경고: {line_num}번째 줄 JSON 파싱 오류: {e}")
                continue
            except Exception as e:
                print(f"경고: {line_num}번째 줄 처리 오류: {e}")
                continue

    if not cell_counts:
        return None

    return {
        "cell_counts": cell_counts,
        "total_examples": len(cell_counts),
        "total_highlighted_cells": total_highlighted_cells,
        "single_cell_count": single_cell_count,
        "single_row_count": single_row_count,
        "single_col_count": single_col_count,
        "multiple_rows_cols_count": multiple_rows_cols_count,
        "header_cell_count": header_cell_count,
    }


def main():
    """메인 함수"""
    data_file = "totto_data/totto_train_data.jsonl"

    print("=" * 60)
    print("하이라이트 셀(Highlighted Cells) 집중 분석")
    print("=" * 60)
    print()

    results = analyze_highlighted_cells(data_file)

    if results is None:
        print("분석할 데이터가 없습니다.")
        return

    cell_counts = results["cell_counts"]

    # 1. 하이라이트 셀 개수 통계
    print("1. 하이라이트 셀 개수 통계")
    print("-" * 60)
    print(f"  최소값:     {min(cell_counts):>6}")
    print(f"  최대값:     {max(cell_counts):>6}")
    print(f"  평균값:     {statistics.mean(cell_counts):>6.2f}")
    print(f"  중앙값:     {statistics.median(cell_counts):>6.2f}")
    if len(cell_counts) > 1:
        print(f"  표준편차:   {statistics.stdev(cell_counts):>6.2f}")
    print()

    # 2. 구조적 분포
    print("2. 구조적 분포")
    print("-" * 60)
    total_examples = results["total_examples"]
    print(
        f"  단일 셀:                 {results['single_cell_count']:>6} ({results['single_cell_count']/total_examples*100:>5.2f}%)"
    )
    print(
        f"  단일 행 (여러 열):       {results['single_row_count']:>6} ({results['single_row_count']/total_examples*100:>5.2f}%)"
    )
    print(
        f"  단일 열 (여러 행):       {results['single_col_count']:>6} ({results['single_col_count']/total_examples*100:>5.2f}%)"
    )
    print(
        f"  여러 행과 열에 분산:     {results['multiple_rows_cols_count']:>6} ({results['multiple_rows_cols_count']/total_examples*100:>5.2f}%)"
    )
    print()

    # 3. 헤더 셀 비중
    print("3. 헤더 셀 비중")
    print("-" * 60)
    total_cells = results["total_highlighted_cells"]
    header_ratio = (
        (results["header_cell_count"] / total_cells * 100) if total_cells > 0 else 0
    )
    print(f"  헤더 셀 개수:            {results['header_cell_count']:>6}")
    print(f"  전체 하이라이트 셀:      {total_cells:>6}")
    print(f"  헤더 셀 비중:            {header_ratio:>6.2f}%")
    print()

    # 분포 히스토그램
    print("4. 하이라이트 셀 개수 분포")
    print("-" * 60)
    count_dist = Counter(cell_counts)
    for count in sorted(count_dist.keys()):
        bar = "█" * (count_dist[count] // max(1, total_examples // 50))
        print(f"  {count:>3}개: {count_dist[count]:>4}개 예제 {bar}")
    print()

    print("=" * 60)
    print("분석 완료")
    print("=" * 60)

    # 결과 저장
    os.makedirs("EDA/results", exist_ok=True)

    # CSV 저장
    csv_path = "EDA/results/02_highlighted_cells_analysis.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["항목", "값"])
        writer.writerow(["하이라이트 셀 개수 - 최소값", min(cell_counts)])
        writer.writerow(["하이라이트 셀 개수 - 최대값", max(cell_counts)])
        writer.writerow(
            ["하이라이트 셀 개수 - 평균값", f"{statistics.mean(cell_counts):.2f}"]
        )
        writer.writerow(
            ["하이라이트 셀 개수 - 중앙값", f"{statistics.median(cell_counts):.2f}"]
        )
        if len(cell_counts) > 1:
            writer.writerow(
                [
                    "하이라이트 셀 개수 - 표준편차",
                    f"{statistics.stdev(cell_counts):.2f}",
                ]
            )
        writer.writerow(["단일 셀", results["single_cell_count"]])
        writer.writerow(["단일 행 (여러 열)", results["single_row_count"]])
        writer.writerow(["단일 열 (여러 행)", results["single_col_count"]])
        writer.writerow(["여러 행과 열에 분산", results["multiple_rows_cols_count"]])
        writer.writerow(["헤더 셀 개수", results["header_cell_count"]])
        writer.writerow(["전체 하이라이트 셀", total_cells])
        writer.writerow(["헤더 셀 비중(%)", f"{header_ratio:.2f}"])
    print(f"\n결과가 저장되었습니다: {csv_path}")

    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 1. 하이라이트 셀 개수 분포 히스토그램
    ax1 = axes[0]
    # 적응적 bins 설정: 작은 값은 세밀하게, 큰 값은 넓게
    max_count = max(cell_counts)
    min_count = min(cell_counts)

    if max_count <= 20:
        # 작은 범위: 각 값마다 bin
        bins = max_count - min_count + 1
        ax1.hist(cell_counts, bins=bins, edgecolor="black", alpha=0.7, color="#1f77b4")
        ax1.set_xlabel("하이라이트 셀 개수", fontsize=11)
        ax1.set_ylabel("빈도", fontsize=11)
        ax1.set_title("하이라이트 셀 개수 분포", fontsize=12, fontweight="bold")
        ax1.grid(axis="y", alpha=0.3)
    elif max_count <= 100:
        # 중간 범위: 1-10은 1개씩, 11-100은 5개씩
        bins_list = list(range(min_count, min(11, max_count + 1)))
        if max_count > 10:
            bins_list.extend(range(11, max_count + 1, 5))
            if bins_list[-1] < max_count:
                bins_list.append(max_count)
        ax1.hist(
            cell_counts, bins=bins_list, edgecolor="black", alpha=0.7, color="#1f77b4"
        )
        ax1.set_xlabel("하이라이트 셀 개수", fontsize=11)
        ax1.set_ylabel("빈도", fontsize=11)
        ax1.set_title("하이라이트 셀 개수 분포", fontsize=12, fontweight="bold")
        ax1.grid(axis="y", alpha=0.3)
    else:
        # 큰 범위: 로그 스케일 사용
        log_counts = [np.log10(max(1, c)) for c in cell_counts]
        ax1.hist(log_counts, bins=50, edgecolor="black", alpha=0.7, color="#1f77b4")
        ax1.set_xlabel("하이라이트 셀 개수 (로그 스케일)", fontsize=11)
        ax1.set_ylabel("빈도", fontsize=11)
        ax1.set_title("하이라이트 셀 개수 분포", fontsize=12, fontweight="bold")
        # 로그 스케일 x축 레이블을 원래 값으로 변환
        tick_values = [
            x for x in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000] if x <= max_count
        ]
        ax1.set_xticks([np.log10(x) for x in tick_values])
        ax1.set_xticklabels([str(x) for x in tick_values])
        ax1.grid(axis="y", alpha=0.3)

    # 2. 구조적 분포 파이 차트
    ax2 = axes[1]
    labels = ["단일 셀", "단일 행 (여러 열)", "단일 열 (여러 행)", "여러 행/열"]
    sizes = [
        results["single_cell_count"],
        results["single_row_count"],
        results["single_col_count"],
        results["multiple_rows_cols_count"],
    ]
    # 0이 아닌 항목만 표시
    filtered_data = [(label, size) for label, size in zip(labels, sizes) if size > 0]
    if filtered_data:
        filtered_labels, filtered_sizes = zip(*filtered_data)
        colors = ["#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]
        ax2.pie(
            filtered_sizes,
            labels=filtered_labels,
            autopct="%1.1f%%",
            startangle=90,
            colors=colors[: len(filtered_sizes)],
        )
        ax2.set_title("구조적 분포", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plot_path = "EDA/results/02_highlighted_cells_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"시각화가 저장되었습니다: {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()
