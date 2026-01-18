#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
메타데이터 및 텍스트 분석

이 스크립트는 표 외부의 텍스트 정보가 답변 생성에 기여하는 정도를 파악합니다.
어노테이터가 얼마나 많은 정보를 수정했는지도 확인합니다.

분석 내용:
    1. 제목 분석:
       - table_page_title과 table_section_title의 평균 단어 수
       - 정보가 누락된 샘플의 비율
    2. 문장 길이 분포:
       - final_sentence의 단어 수 분포
       - original_sentence의 단어 수 분포
    3. 수정 강도 분석:
       - original_sentence와 final_sentence 간의 편집 거리
       - 길이 차이

사용 데이터:
    - totto_data/totto_train_data.jsonl

출력 형식:
    - 제목 통계 및 누락 비율
    - 문장 길이 통계
    - 수정 강도 통계
"""

import os
import json
import csv
import statistics
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.family"] = "Malgun Gothic"  # 한글 폰트 설정
plt.rcParams["axes.unicode_minus"] = False  # 마이너스 기호 깨짐 방지
from difflib import SequenceMatcher


def word_count(text):
    """텍스트의 단어 수를 계산합니다."""
    if not text or not isinstance(text, str):
        return 0
    # 공백으로 분리하여 단어 수 계산
    words = text.split()
    return len(words)


def edit_distance(s1, s2):
    """
    두 문자열 간의 편집 거리를 계산합니다.
    SequenceMatcher를 사용하여 유사도를 계산하고, 이를 기반으로 거리를 추정합니다.
    """
    if not s1 and not s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)

    matcher = SequenceMatcher(None, s1, s2)
    similarity = matcher.ratio()
    max_len = max(len(s1), len(s2))
    # 유사도로부터 거리를 추정 (근사치)
    distance = int((1 - similarity) * max_len)
    return distance


def analyze_metadata_text(data_file):
    """
    메타데이터와 텍스트를 분석합니다.

    Args:
        data_file: JSONL 파일 경로

    Returns:
        dict: 분석 결과
    """
    page_title_word_counts = []
    section_title_word_counts = []
    page_title_missing = 0
    section_title_missing = 0

    final_sentence_lengths = []
    original_sentence_lengths = []

    edit_distances = []
    length_differences = []

    total_examples = 0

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
                total_examples += 1

                # 제목 분석
                page_title = data.get("table_page_title", "")
                section_title = data.get("table_section_title", "")

                if page_title and isinstance(page_title, str) and page_title.strip():
                    page_title_word_counts.append(word_count(page_title))
                else:
                    page_title_missing += 1

                if (
                    section_title
                    and isinstance(section_title, str)
                    and section_title.strip()
                ):
                    section_title_word_counts.append(word_count(section_title))
                else:
                    section_title_missing += 1

                # 문장 분석
                sentence_annotations = data.get("sentence_annotations", [])
                if sentence_annotations:
                    for ann in sentence_annotations:
                        original = ann.get("original_sentence", "")
                        final = ann.get("final_sentence", "")

                        if original:
                            original_sentence_lengths.append(word_count(original))
                        if final:
                            final_sentence_lengths.append(word_count(final))

                        # 수정 강도 분석
                        if original and final:
                            edit_dist = edit_distance(original, final)
                            edit_distances.append(edit_dist)

                            orig_len = word_count(original)
                            final_len = word_count(final)
                            length_diff = abs(orig_len - final_len)
                            length_differences.append(length_diff)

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
        "page_title_word_counts": page_title_word_counts,
        "section_title_word_counts": section_title_word_counts,
        "page_title_missing": page_title_missing,
        "section_title_missing": section_title_missing,
        "final_sentence_lengths": final_sentence_lengths,
        "original_sentence_lengths": original_sentence_lengths,
        "edit_distances": edit_distances,
        "length_differences": length_differences,
    }


def print_statistics(name, values):
    """통계값을 출력합니다."""
    if not values:
        print(f"  데이터 없음")
        return

    print(f"  최소값:     {min(values):>6}")
    print(f"  최대값:     {max(values):>6}")
    print(f"  평균값:     {statistics.mean(values):>6.2f}")
    print(f"  중앙값:     {statistics.median(values):>6.2f}")
    if len(values) > 1:
        print(f"  표준편차:   {statistics.stdev(values):>6.2f}")


def main():
    """메인 함수"""
    data_file = "totto_data/totto_train_data.jsonl"

    print("=" * 60)
    print("메타데이터 및 텍스트 분석")
    print("=" * 60)
    print()

    results = analyze_metadata_text(data_file)

    if results is None:
        print("분석할 데이터가 없습니다.")
        return

    total_examples = results["total_examples"]

    # 1. 제목 분석
    print("1. 제목 분석")
    print("-" * 60)

    print("table_page_title:")
    if results["page_title_word_counts"]:
        print_statistics("단어 수", results["page_title_word_counts"])
    else:
        print("  데이터 없음")
    page_missing_ratio = (
        (results["page_title_missing"] / total_examples * 100)
        if total_examples > 0
        else 0
    )
    print(
        f"  누락된 샘플:            {results['page_title_missing']:>6} ({page_missing_ratio:>5.2f}%)"
    )
    print()

    print("table_section_title:")
    if results["section_title_word_counts"]:
        print_statistics("단어 수", results["section_title_word_counts"])
    else:
        print("  데이터 없음")
    section_missing_ratio = (
        (results["section_title_missing"] / total_examples * 100)
        if total_examples > 0
        else 0
    )
    print(
        f"  누락된 샘플:            {results['section_title_missing']:>6} ({section_missing_ratio:>5.2f}%)"
    )
    print()

    # 2. 문장 길이 분포
    print("2. 문장 길이 분포")
    print("-" * 60)

    print("original_sentence 단어 수:")
    print_statistics("단어 수", results["original_sentence_lengths"])
    print()

    print("final_sentence 단어 수:")
    print_statistics("단어 수", results["final_sentence_lengths"])
    print()

    # 3. 수정 강도 분석
    print("3. 수정 강도 분석")
    print("-" * 60)

    print("편집 거리 (original_sentence vs final_sentence):")
    print_statistics("편집 거리", results["edit_distances"])
    print()

    print("길이 차이 (절대값):")
    print_statistics("길이 차이", results["length_differences"])
    print()

    # 추가 통계
    if results["edit_distances"]:
        avg_edit_ratio = (
            statistics.mean(results["edit_distances"])
            / max(1, statistics.mean(results["original_sentence_lengths"]))
            * 100
            if results["original_sentence_lengths"]
            else 0
        )
        print(f"평균 편집 비율:          {avg_edit_ratio:>6.2f}%")
        print()

    print("=" * 60)
    print("분석 완료")
    print("=" * 60)

    # 결과 저장
    os.makedirs("EDA/results", exist_ok=True)

    # CSV 저장
    csv_path = "EDA/results/04_metadata_text_analysis.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["항목", "값"])

        if results["page_title_word_counts"]:
            writer.writerow(
                ["page_title 단어 수 - 최소값", min(results["page_title_word_counts"])]
            )
            writer.writerow(
                ["page_title 단어 수 - 최대값", max(results["page_title_word_counts"])]
            )
            writer.writerow(
                [
                    "page_title 단어 수 - 평균값",
                    f"{statistics.mean(results['page_title_word_counts']):.2f}",
                ]
            )
            writer.writerow(
                [
                    "page_title 단어 수 - 중앙값",
                    f"{statistics.median(results['page_title_word_counts']):.2f}",
                ]
            )
        writer.writerow(["page_title 누락 샘플", results["page_title_missing"]])
        writer.writerow(["page_title 누락 비율(%)", f"{page_missing_ratio:.2f}"])

        if results["section_title_word_counts"]:
            writer.writerow(
                [
                    "section_title 단어 수 - 최소값",
                    min(results["section_title_word_counts"]),
                ]
            )
            writer.writerow(
                [
                    "section_title 단어 수 - 최대값",
                    max(results["section_title_word_counts"]),
                ]
            )
            writer.writerow(
                [
                    "section_title 단어 수 - 평균값",
                    f"{statistics.mean(results['section_title_word_counts']):.2f}",
                ]
            )
            writer.writerow(
                [
                    "section_title 단어 수 - 중앙값",
                    f"{statistics.median(results['section_title_word_counts']):.2f}",
                ]
            )
        writer.writerow(["section_title 누락 샘플", results["section_title_missing"]])
        writer.writerow(["section_title 누락 비율(%)", f"{section_missing_ratio:.2f}"])

        if results["original_sentence_lengths"]:
            writer.writerow(
                [
                    "original_sentence 단어 수 - 최소값",
                    min(results["original_sentence_lengths"]),
                ]
            )
            writer.writerow(
                [
                    "original_sentence 단어 수 - 최대값",
                    max(results["original_sentence_lengths"]),
                ]
            )
            writer.writerow(
                [
                    "original_sentence 단어 수 - 평균값",
                    f"{statistics.mean(results['original_sentence_lengths']):.2f}",
                ]
            )
            writer.writerow(
                [
                    "original_sentence 단어 수 - 중앙값",
                    f"{statistics.median(results['original_sentence_lengths']):.2f}",
                ]
            )

        if results["final_sentence_lengths"]:
            writer.writerow(
                [
                    "final_sentence 단어 수 - 최소값",
                    min(results["final_sentence_lengths"]),
                ]
            )
            writer.writerow(
                [
                    "final_sentence 단어 수 - 최대값",
                    max(results["final_sentence_lengths"]),
                ]
            )
            writer.writerow(
                [
                    "final_sentence 단어 수 - 평균값",
                    f"{statistics.mean(results['final_sentence_lengths']):.2f}",
                ]
            )
            writer.writerow(
                [
                    "final_sentence 단어 수 - 중앙값",
                    f"{statistics.median(results['final_sentence_lengths']):.2f}",
                ]
            )

        if results["edit_distances"]:
            writer.writerow(["편집 거리 - 최소값", min(results["edit_distances"])])
            writer.writerow(["편집 거리 - 최대값", max(results["edit_distances"])])
            writer.writerow(
                [
                    "편집 거리 - 평균값",
                    f"{statistics.mean(results['edit_distances']):.2f}",
                ]
            )
            writer.writerow(
                [
                    "편집 거리 - 중앙값",
                    f"{statistics.median(results['edit_distances']):.2f}",
                ]
            )

        if results["length_differences"]:
            writer.writerow(["길이 차이 - 최소값", min(results["length_differences"])])
            writer.writerow(["길이 차이 - 최대값", max(results["length_differences"])])
            writer.writerow(
                [
                    "길이 차이 - 평균값",
                    f"{statistics.mean(results['length_differences']):.2f}",
                ]
            )
            writer.writerow(
                [
                    "길이 차이 - 중앙값",
                    f"{statistics.median(results['length_differences']):.2f}",
                ]
            )
    print(f"\n결과가 저장되었습니다: {csv_path}")

    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. 문장 길이 분포 비교
    ax1 = axes[0, 0]
    if results["original_sentence_lengths"] and results["final_sentence_lengths"]:
        all_lengths = results["original_sentence_lengths"] + results["final_sentence_lengths"]
        max_len = max(all_lengths)
        min_len = min(all_lengths)
        # 적응적 bins: 최대 50개 bins 사용
        num_bins = min(50, max(20, max_len - min_len + 1))
        
        ax1.hist(
            results["original_sentence_lengths"],
            bins=num_bins,
            alpha=0.6,
            label="original_sentence",
            color="#1f77b4",
            edgecolor="black",
        )
        ax1.hist(
            results["final_sentence_lengths"],
            bins=num_bins,
            alpha=0.6,
            label="final_sentence",
            color="#ff7f0e",
            edgecolor="black",
        )
        ax1.set_xlabel("단어 수", fontsize=11)
        ax1.set_ylabel("빈도", fontsize=11)
        ax1.set_title("문장 길이 분포 비교", fontsize=12, fontweight="bold")
        ax1.legend()
        ax1.grid(axis="y", alpha=0.3)

    # 2. 제목 단어 수 분포
    ax2 = axes[0, 1]
    if results["page_title_word_counts"]:
        page_counts = results["page_title_word_counts"]
        max_page = max(page_counts)
        min_page = min(page_counts)
        num_bins = min(50, max(20, max_page - min_page + 1))
        
        ax2.hist(
            page_counts,
            bins=num_bins,
            edgecolor="black",
            alpha=0.7,
            color="#2ca02c",
        )
        ax2.set_xlabel("단어 수", fontsize=11)
        ax2.set_ylabel("빈도", fontsize=11)
        ax2.set_title("page_title 단어 수 분포", fontsize=12, fontweight="bold")
        ax2.grid(axis="y", alpha=0.3)

    # 3. 편집 거리 분포
    ax3 = axes[1, 0]
    if results["edit_distances"]:
        edit_dists = results["edit_distances"]
        max_edit = max(edit_dists)
        min_edit = min(edit_dists)
        num_bins = min(50, max(20, max_edit - min_edit + 1))
        
        ax3.hist(
            edit_dists,
            bins=num_bins,
            edgecolor="black",
            alpha=0.7,
            color="#d62728",
        )
        ax3.set_xlabel("편집 거리", fontsize=11)
        ax3.set_ylabel("빈도", fontsize=11)
        ax3.set_title("편집 거리 분포", fontsize=12, fontweight="bold")
        ax3.grid(axis="y", alpha=0.3)

    # 4. 길이 차이 분포
    ax4 = axes[1, 1]
    if results["length_differences"]:
        len_diffs = results["length_differences"]
        max_diff = max(len_diffs)
        min_diff = min(len_diffs)
        num_bins = min(50, max(20, max_diff - min_diff + 1))
        
        ax4.hist(
            len_diffs,
            bins=num_bins,
            edgecolor="black",
            alpha=0.7,
            color="#9467bd",
        )
        ax4.set_xlabel("길이 차이", fontsize=11)
        ax4.set_ylabel("빈도", fontsize=11)
        ax4.set_title("문장 길이 차이 분포", fontsize=12, fontweight="bold")
        ax4.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = "EDA/results/04_metadata_text_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"시각화가 저장되었습니다: {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()
