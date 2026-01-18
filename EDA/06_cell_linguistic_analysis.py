#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
하이라이트 셀의 언어적 특성 및 개체명(Entity) 분석

표 데이터의 내용이 어떤 성격(날짜, 숫자, 사람 이름, 장소 등)인지에 따라
모델이 학습해야 할 어휘 영역이 달라집니다.

분석 내용:
    1. 데이터 타입 분류: 하이라이트된 셀의 값이 숫자인지, 날짜 형식인지,
       아니면 일반 텍스트인지 비율을 파악합니다.
    2. 개체명 분석(Named Entity Recognition): 인명(PER), 지명(LOC),
       조직명(ORG) 등이 하이라이트 셀에 얼마나 포함되어 있는지 분석합니다.

사용 데이터:
    - totto_data/totto_train_data.jsonl

출력 형식:
    - 데이터 타입 분포 통계
    - 개체명 분포 통계
    - 시각화 (파이 차트, 막대 그래프)
"""

import os
import json
import csv
import statistics
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
from collections import Counter


def classify_data_type(value):
    """
    셀 값의 데이터 타입을 분류합니다.

    Args:
        value: 셀 값 (문자열)

    Returns:
        str: 'number', 'date', 'text' 중 하나
    """
    if not value or not isinstance(value, str):
        return "text"

    value = value.strip()

    # 숫자 체크 (정수, 소수, 퍼센트, 통화 기호 포함)
    if re.match(r"^[\d,\.\-\+%\$€£¥]+$", value):
        # 날짜 패턴 제외
        if not re.match(r"^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}", value):
            return "number"

    # 날짜 패턴 체크
    date_patterns = [
        r"^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}",  # YYYY-MM-DD, MM/DD/YYYY 등
        r"^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}",
        r"^(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}",
        r"^\d{1,2}\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}",
    ]

    for pattern in date_patterns:
        if re.search(pattern, value, re.IGNORECASE):
            return "date"

    return "text"


def detect_named_entity(value):
    """
    간단한 휴리스틱을 사용하여 개체명을 탐지합니다.

    Args:
        value: 셀 값 (문자열)

    Returns:
        list: 탐지된 개체명 타입 리스트 ['PER', 'LOC', 'ORG', 'MISC']
    """
    if not value or not isinstance(value, str):
        return []

    entities = []
    value_lower = value.lower()

    # 지명(LOC) 패턴: "City", "State", "Country", "River", "Mountain" 등
    loc_keywords = [
        "city",
        "state",
        "country",
        "river",
        "mountain",
        "island",
        "ocean",
        "sea",
        "lake",
        "park",
        "street",
        "avenue",
        "road",
    ]
    if any(keyword in value_lower for keyword in loc_keywords):
        entities.append("LOC")

    # 조직명(ORG) 패턴: "Inc.", "Corp.", "Ltd.", "University", "College" 등
    org_keywords = [
        "inc",
        "corp",
        "ltd",
        "llc",
        "university",
        "college",
        "school",
        "company",
        "corporation",
        "organization",
        "club",
        "team",
        "association",
        "foundation",
    ]
    if any(keyword in value_lower for keyword in org_keywords):
        entities.append("ORG")

    # 인명(PER) 패턴: 대문자로 시작하는 2-3단어 조합 (간단한 휴리스틱)
    words = value.split()
    if len(words) >= 2 and len(words) <= 4:
        if all(word[0].isupper() if word else False for word in words if word):
            # 일반적인 단어 제외
            common_words = ["the", "of", "and", "in", "on", "at", "for", "to"]
            if not any(word.lower() in common_words for word in words):
                entities.append("PER")

    # 기타(MISC): 숫자나 특수문자가 없는 순수 텍스트
    if not entities and re.match(r"^[A-Za-z\s]+$", value):
        if len(value.split()) >= 2:
            entities.append("MISC")

    return entities


def analyze_cell_linguistic(data_file):
    """
    하이라이트 셀의 언어적 특성을 분석합니다.

    Args:
        data_file: JSONL 파일 경로

    Returns:
        dict: 분석 결과
    """
    data_types = {"number": 0, "date": 0, "text": 0}
    entity_types = {"PER": 0, "LOC": 0, "ORG": 0, "MISC": 0, "NONE": 0}
    total_cells = 0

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

                for cell in highlighted_cells:
                    if isinstance(cell, list) and len(cell) >= 2:
                        row_idx, col_idx = cell[0], cell[1]

                        if row_idx < len(table) and col_idx < len(table[row_idx]):
                            cell_data = table[row_idx][col_idx]
                            cell_value = cell_data.get("value", "")

                            if cell_value:
                                total_cells += 1

                                # 데이터 타입 분류
                                data_type = classify_data_type(cell_value)
                                data_types[data_type] += 1

                                # 개체명 탐지
                                entities = detect_named_entity(cell_value)
                                if entities:
                                    for entity in entities:
                                        entity_types[entity] += 1
                                else:
                                    entity_types["NONE"] += 1

            except json.JSONDecodeError as e:
                print(f"경고: {line_num}번째 줄 JSON 파싱 오류: {e}")
                continue
            except Exception as e:
                print(f"경고: {line_num}번째 줄 처리 오류: {e}")
                continue

    if total_cells == 0:
        return None

    return {
        "data_types": data_types,
        "entity_types": entity_types,
        "total_cells": total_cells,
    }


def main():
    """메인 함수"""
    data_file = "totto_data/totto_train_data.jsonl"

    print("=" * 60)
    print("하이라이트 셀의 언어적 특성 및 개체명 분석")
    print("=" * 60)
    print()

    results = analyze_cell_linguistic(data_file)

    if results is None:
        print("분석할 데이터가 없습니다.")
        return

    total_cells = results["total_cells"]

    # 1. 데이터 타입 분류
    print("1. 데이터 타입 분류")
    print("-" * 60)
    data_types = results["data_types"]
    for dtype, count in data_types.items():
        ratio = (count / total_cells * 100) if total_cells > 0 else 0
        dtype_name = {"number": "숫자", "date": "날짜", "text": "텍스트"}.get(
            dtype, dtype
        )
        print(f"  {dtype_name:15} {count:>8} ({ratio:>5.2f}%)")
    print()

    # 2. 개체명 분석
    print("2. 개체명 분석")
    print("-" * 60)
    entity_types = results["entity_types"]
    entity_names = {
        "PER": "인명",
        "LOC": "지명",
        "ORG": "조직명",
        "MISC": "기타",
        "NONE": "없음",
    }
    for entity, count in entity_types.items():
        ratio = (count / total_cells * 100) if total_cells > 0 else 0
        entity_name = entity_names.get(entity, entity)
        print(f"  {entity_name:15} {count:>8} ({ratio:>5.2f}%)")
    print()

    print("=" * 60)
    print("분석 완료")
    print("=" * 60)

    # 결과 저장
    os.makedirs("EDA/results", exist_ok=True)

    # CSV 저장
    csv_path = "EDA/results/06_cell_linguistic_analysis.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["항목", "값"])
        writer.writerow(["전체 셀 개수", total_cells])
        writer.writerow([])
        writer.writerow(["데이터 타입", "개수", "비율(%)"])
        for dtype, count in data_types.items():
            ratio = (count / total_cells * 100) if total_cells > 0 else 0
            dtype_name = {"number": "숫자", "date": "날짜", "text": "텍스트"}.get(
                dtype, dtype
            )
            writer.writerow([dtype_name, count, f"{ratio:.2f}"])
        writer.writerow([])
        writer.writerow(["개체명 타입", "개수", "비율(%)"])
        for entity, count in entity_types.items():
            ratio = (count / total_cells * 100) if total_cells > 0 else 0
            entity_name = entity_names.get(entity, entity)
            writer.writerow([entity_name, count, f"{ratio:.2f}"])
    print(f"\n결과가 저장되었습니다: {csv_path}")

    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 1. 데이터 타입 분포 파이 차트
    ax1 = axes[0]
    labels = [
        {"number": "숫자", "date": "날짜", "text": "텍스트"}.get(d, d)
        for d in data_types.keys()
    ]
    sizes = list(data_types.values())
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    ax1.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90, colors=colors)
    ax1.set_title("하이라이트 셀 데이터 타입 분포", fontsize=12, fontweight="bold")

    # 2. 개체명 분포 막대 그래프
    ax2 = axes[1]
    entity_labels = [
        entity_names.get(k, k) for k in entity_types.keys() if entity_types[k] > 0
    ]
    entity_counts = [
        entity_types[k] for k in entity_types.keys() if entity_types[k] > 0
    ]
    colors_bar = ["#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
    bars = ax2.bar(entity_labels, entity_counts, color=colors_bar[: len(entity_labels)])
    ax2.set_xlabel("개체명 타입", fontsize=11)
    ax2.set_ylabel("빈도", fontsize=11)
    ax2.set_title("하이라이트 셀 개체명 분포", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    # 막대 위에 값 표시
    for bar in bars:
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{int(height)}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plot_path = "EDA/results/06_cell_linguistic_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"시각화가 저장되었습니다: {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()
