#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
복합적 난이도 요소 분석

여러 셀·행·열 간 비교가 필요한 사례와 테이블 외부의 배경지식을 요구하는 경우를 분석합니다.
이러한 복합적 난이도 요소는 모델의 성능에 큰 영향을 미칩니다.

분석 내용:
    1. 셀 간 비교 필요성: 여러 셀·행·열 간 비교가 필요한 사례
    2. 배경지식 요구: 테이블에 없는 정보가 문장에 포함된 경우

사용 데이터:
    - totto_data/totto_train_data.jsonl

출력 형식:
    - 복합 난이도 요소 통계
    - 비교 필요성 분석
    - 배경지식 요구 분석
    - 시각화
"""

import os
import json
import csv
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
from collections import Counter


def extract_words(text):
    """텍스트에서 단어를 추출합니다."""
    if not text or not isinstance(text, str):
        return set()
    words = re.findall(r"\b\w+\b", text.lower())
    return set(words)


def detect_cell_comparison(highlighted_cells, final_sentence):
    """
    셀 간 비교가 필요한지 확인합니다.

    여러 셀·행·열 간 비교 키워드가 있는지 확인
    """
    if len(highlighted_cells) < 2:
        return False

    sentence_lower = final_sentence.lower()

    # 비교 키워드
    comparison_keywords = [
        "compare",
        "comparison",
        "versus",
        "vs",
        "between",
        "among",
        "different",
        "difference",
        "similar",
        "same",
        "both",
        "all",
        "each",
        "respectively",
        "respectively",
        "respectively",
    ]

    # 행/열이 여러 개인지 확인
    rows = set()
    cols = set()
    for cell in highlighted_cells:
        if isinstance(cell, list) and len(cell) >= 2:
            rows.add(cell[0])
            cols.add(cell[1])

    # 여러 행 또는 여러 열이 있고 비교 키워드가 있으면 비교 필요
    has_multiple_rows = len(rows) > 1
    has_multiple_cols = len(cols) > 1
    has_comparison_keyword = any(
        keyword in sentence_lower for keyword in comparison_keywords
    )

    return (has_multiple_rows or has_multiple_cols) and has_comparison_keyword


def detect_background_knowledge(
    table, highlighted_cells, final_sentence, page_title, section_title
):
    """
    배경지식이 요구되는지 확인합니다.

    final_sentence에 포함된 단어 중 하이라이트 셀과 메타데이터에 없는 단어의 비율
    """
    # 하이라이트 셀 단어 추출
    cell_words = set()
    for cell in highlighted_cells:
        if isinstance(cell, list) and len(cell) >= 2:
            row_idx, col_idx = cell[0], cell[1]
            if row_idx < len(table) and col_idx < len(table[row_idx]):
                cell_data = table[row_idx][col_idx]
                cell_value = cell_data.get("value", "")
                cell_words.update(extract_words(cell_value))

    # 메타데이터 단어 추출
    metadata_words = extract_words(page_title) | extract_words(section_title)

    # 모든 표 정보 단어
    table_words = cell_words | metadata_words

    # 문장 단어
    sentence_words = extract_words(final_sentence)

    # 표에 없는 단어 (배경지식)
    background_words = sentence_words - table_words

    # 배경지식 비율
    if len(sentence_words) > 0:
        background_ratio = len(background_words) / len(sentence_words)
        return background_ratio > 0.3  # 30% 이상이면 배경지식 요구
    return False


def analyze_complexity(data_file):
    """
    복합적 난이도 요소를 분석합니다.

    Args:
        data_file: JSONL 파일 경로

    Returns:
        dict: 분석 결과
    """
    total_examples = 0
    cell_comparison_count = 0
    background_knowledge_count = 0
    both_complex_count = 0

    background_ratios = []  # 배경지식 비율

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
                sentence_annotations = data.get("sentence_annotations", [])
                page_title = data.get("table_page_title", "")
                section_title = data.get("table_section_title", "")

                if not highlighted_cells or not sentence_annotations:
                    continue

                for ann in sentence_annotations:
                    final_sentence = ann.get("final_sentence", "")
                    if not final_sentence:
                        continue

                    total_examples += 1

                    # 셀 간 비교 필요성
                    needs_comparison = detect_cell_comparison(
                        highlighted_cells, final_sentence
                    )
                    if needs_comparison:
                        cell_comparison_count += 1

                    # 배경지식 요구
                    needs_background = detect_background_knowledge(
                        table,
                        highlighted_cells,
                        final_sentence,
                        page_title,
                        section_title,
                    )
                    if needs_background:
                        background_knowledge_count += 1

                    if needs_comparison and needs_background:
                        both_complex_count += 1

                    # 배경지식 비율 계산
                    cell_words = set()
                    for cell in highlighted_cells:
                        if isinstance(cell, list) and len(cell) >= 2:
                            row_idx, col_idx = cell[0], cell[1]
                            if row_idx < len(table) and col_idx < len(table[row_idx]):
                                cell_data = table[row_idx][col_idx]
                                cell_value = cell_data.get("value", "")
                                cell_words.update(extract_words(cell_value))

                    metadata_words = extract_words(page_title) | extract_words(
                        section_title
                    )
                    table_words = cell_words | metadata_words
                    sentence_words = extract_words(final_sentence)

                    if len(sentence_words) > 0:
                        background_words = sentence_words - table_words
                        background_ratio = len(background_words) / len(sentence_words)
                        background_ratios.append(background_ratio)

            except json.JSONDecodeError as e:
                print(f"경고: {line_num}번째 줄 JSON 파싱 오류: {e}")
                continue
            except Exception as e:
                print(f"경고: {line_num}번째 줄 처리 오류: {e}")
                continue

    if total_examples == 0:
        return None

    return {
        "total_examples": total_examples,
        "cell_comparison_count": cell_comparison_count,
        "background_knowledge_count": background_knowledge_count,
        "both_complex_count": both_complex_count,
        "background_ratios": background_ratios,
    }


def main():
    """메인 함수"""
    data_file = "totto_data/totto_train_data.jsonl"

    print("=" * 60)
    print("복합적 난이도 요소 분석")
    print("=" * 60)
    print()

    results = analyze_complexity(data_file)

    if results is None:
        print("분석할 데이터가 없습니다.")
        return

    total_examples = results["total_examples"]
    comparison_ratio = (
        (results["cell_comparison_count"] / total_examples * 100)
        if total_examples > 0
        else 0
    )
    background_ratio = (
        (results["background_knowledge_count"] / total_examples * 100)
        if total_examples > 0
        else 0
    )
    both_ratio = (
        (results["both_complex_count"] / total_examples * 100)
        if total_examples > 0
        else 0
    )

    # 1. 복합 난이도 요소 통계
    print("1. 복합 난이도 요소 통계")
    print("-" * 60)
    print(
        f"  셀 간 비교 필요:           {results['cell_comparison_count']:>8} ({comparison_ratio:>5.2f}%)"
    )
    print(
        f"  배경지식 요구:             {results['background_knowledge_count']:>8} ({background_ratio:>5.2f}%)"
    )
    print(
        f"  둘 다 해당:                {results['both_complex_count']:>8} ({both_ratio:>5.2f}%)"
    )
    print(f"  전체 예제:                 {total_examples:>8}")
    print()

    # 2. 배경지식 비율 통계
    if results["background_ratios"]:
        import statistics

        print("2. 배경지식 비율 통계")
        print("-" * 60)
        print(f"  최소값:     {min(results['background_ratios']):>6.4f}")
        print(f"  최대값:     {max(results['background_ratios']):>6.4f}")
        print(f"  평균값:     {statistics.mean(results['background_ratios']):>6.4f}")
        print(f"  중앙값:     {statistics.median(results['background_ratios']):>6.4f}")
        if len(results["background_ratios"]) > 1:
            print(
                f"  표준편차:   {statistics.stdev(results['background_ratios']):>6.4f}"
            )
        print()

    print("=" * 60)
    print("분석 완료")
    print("=" * 60)

    # 결과 저장
    os.makedirs("EDA/results", exist_ok=True)

    # CSV 저장
    csv_path = "EDA/results/11_complexity_analysis.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["항목", "값"])
        writer.writerow(["전체 예제", total_examples])
        writer.writerow(["셀 간 비교 필요", results["cell_comparison_count"]])
        writer.writerow(["셀 간 비교 필요 비율(%)", f"{comparison_ratio:.2f}"])
        writer.writerow(["배경지식 요구", results["background_knowledge_count"]])
        writer.writerow(["배경지식 요구 비율(%)", f"{background_ratio:.2f}"])
        writer.writerow(["둘 다 해당", results["both_complex_count"]])
        writer.writerow(["둘 다 해당 비율(%)", f"{both_ratio:.2f}"])
        if results["background_ratios"]:
            import statistics

            writer.writerow([])
            writer.writerow(
                ["배경지식 비율 - 최소값", f"{min(results['background_ratios']):.4f}"]
            )
            writer.writerow(
                ["배경지식 비율 - 최대값", f"{max(results['background_ratios']):.4f}"]
            )
            writer.writerow(
                [
                    "배경지식 비율 - 평균값",
                    f"{statistics.mean(results['background_ratios']):.4f}",
                ]
            )
            writer.writerow(
                [
                    "배경지식 비율 - 중앙값",
                    f"{statistics.median(results['background_ratios']):.4f}",
                ]
            )
            if len(results["background_ratios"]) > 1:
                writer.writerow(
                    [
                        "배경지식 비율 - 표준편차",
                        f"{statistics.stdev(results['background_ratios']):.4f}",
                    ]
                )
    print(f"\n결과가 저장되었습니다: {csv_path}")

    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 1. 복합 난이도 요소 분포
    ax1 = axes[0]
    labels = ["셀 간 비교", "배경지식 요구", "둘 다", "단순"]
    sizes = [
        results["cell_comparison_count"] - results["both_complex_count"],
        results["background_knowledge_count"] - results["both_complex_count"],
        results["both_complex_count"],
        total_examples
        - results["cell_comparison_count"]
        - results["background_knowledge_count"]
        + results["both_complex_count"],
    ]
    sizes = [max(0, s) for s in sizes]  # 음수 방지
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    ax1.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90, colors=colors)
    ax1.set_title("복합 난이도 요소 분포", fontsize=12, fontweight="bold")

    # 2. 배경지식 비율 분포
    ax2 = axes[1]
    if results["background_ratios"]:
        ax2.hist(
            results["background_ratios"],
            bins=50,
            edgecolor="black",
            alpha=0.7,
            color="#9467bd",
        )
        ax2.set_xlabel("배경지식 비율 (표에 없는 단어 비율)", fontsize=11)
        ax2.set_ylabel("빈도", fontsize=11)
        ax2.set_title("배경지식 요구 비율 분포", fontsize=12, fontweight="bold")
        ax2.grid(axis="y", alpha=0.3)
        import statistics

        ax2.axvline(
            statistics.mean(results["background_ratios"]),
            color="red",
            linestyle="--",
            linewidth=2,
            label=f'평균: {statistics.mean(results["background_ratios"]):.3f}',
        )
        ax2.legend()

    plt.tight_layout()
    plot_path = "EDA/results/11_complexity_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"시각화가 저장되었습니다: {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()
