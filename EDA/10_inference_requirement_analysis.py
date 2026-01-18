#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
추론 요구 문장 분석

논리적·수치적·시간적 추론이 필요한 문장을 분석합니다.
추론이 필요한 경우 모델의 추론 능력이 중요합니다.

분석 내용:
    1. 수치적 추론: 숫자→서수 변환, 계산 등
    2. 시간적 추론: 날짜 비교, 기간 계산 등
    3. 논리적 추론: 비교 연산, 순위 등

사용 데이터:
    - totto_data/totto_train_data.jsonl

출력 형식:
    - 추론 유형별 통계
    - 추론 필요 문장 비율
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
from datetime import datetime


def extract_words(text):
    """텍스트에서 단어를 추출합니다."""
    if not text or not isinstance(text, str):
        return set()
    words = re.findall(r'\b\w+\b', text.lower())
    return set(words)


def detect_numerical_inference(table, highlighted_cells, final_sentence):
    """
    수치적 추론을 탐지합니다.
    
    - 숫자→서수 변환 (1 → first, 1st)
    - 숫자→텍스트 변환 (100 → hundred)
    - 계산 (합계, 평균 등)
    """
    inference_cases = []
    sentence_words = extract_words(final_sentence)
    
    # 서수 변환 사전
    ordinals = {
        1: ["first", "1st"], 2: ["second", "2nd"], 3: ["third", "3rd"],
        4: ["fourth", "4th"], 5: ["fifth", "5th"], 6: ["sixth", "6th"],
        7: ["seventh", "7th"], 8: ["eighth", "8th"], 9: ["ninth", "9th"],
        10: ["tenth", "10th"], 11: ["eleventh", "11th"], 12: ["twelfth", "12th"]
    }
    
    # 숫자→텍스트 변환
    number_words = {
        "hundred", "thousand", "million", "billion",
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"
    }
    
    for cell in highlighted_cells:
        if isinstance(cell, list) and len(cell) >= 2:
            row_idx, col_idx = cell[0], cell[1]
            
            if row_idx < len(table) and col_idx < len(table[row_idx]):
                cell_data = table[row_idx][col_idx]
                cell_value = cell_data.get("value", "").strip()
                
                # 숫자만 있는 경우
                if cell_value and re.match(r'^\d+$', cell_value):
                    num = int(cell_value)
                    
                    # 서수 변환 확인
                    if num in ordinals:
                        for ordinal in ordinals[num]:
                            if ordinal in sentence_words:
                                inference_cases.append({
                                    'type': 'numerical_ordinal',
                                    'cell_value': cell_value,
                                    'sentence_form': ordinal
                                })
                                break
                    
                    # 숫자→텍스트 변환 확인
                    if any(word in sentence_words for word in number_words):
                        # 간단한 체크: 숫자가 문장에 직접 없고 텍스트 형태로만 있으면 추론
                        if cell_value not in final_sentence.lower():
                            inference_cases.append({
                                'type': 'numerical_text',
                                'cell_value': cell_value
                            })
    
    return inference_cases


def detect_temporal_inference(table, highlighted_cells, final_sentence):
    """
    시간적 추론을 탐지합니다.
    
    - 날짜 비교 (earlier, later, before, after)
    - 기간 계산 (years, months, days)
    - 시간 표현 변환
    """
    inference_cases = []
    sentence_lower = final_sentence.lower()
    
    # 시간 비교 키워드
    temporal_keywords = [
        'earlier', 'later', 'before', 'after', 'previous', 'next',
        'ago', 'since', 'until', 'during', 'year', 'month', 'day',
        'decade', 'century', 'period', 'duration'
    ]
    
    has_temporal_keyword = any(keyword in sentence_lower for keyword in temporal_keywords)
    
    # 날짜 형식이 하이라이트 셀에 있는지 확인
    has_date = False
    for cell in highlighted_cells:
        if isinstance(cell, list) and len(cell) >= 2:
            row_idx, col_idx = cell[0], cell[1]
            if row_idx < len(table) and col_idx < len(table[row_idx]):
                cell_data = table[row_idx][col_idx]
                cell_value = cell_data.get("value", "").strip()
                
                # 날짜 패턴 확인
                if re.search(r'\d{1,4}[-/]\d{1,2}[-/]\d{1,4}', cell_value) or \
                   re.search(r'(January|February|March|April|May|June|July|August|September|October|November|December)', 
                            cell_value, re.IGNORECASE):
                    has_date = True
                    break
    
    if has_date and has_temporal_keyword:
        inference_cases.append({
            'type': 'temporal_comparison',
            'description': '날짜 비교 또는 기간 계산'
        })
    
    return inference_cases


def detect_logical_inference(table, highlighted_cells, final_sentence):
    """
    논리적 추론을 탐지합니다.
    
    - 비교 연산 (highest, lowest, best, worst)
    - 순위 (rank, position)
    - 관계 (more than, less than)
    """
    inference_cases = []
    sentence_lower = final_sentence.lower()
    
    # 비교 키워드
    comparison_keywords = [
        'highest', 'lowest', 'best', 'worst', 'largest', 'smallest',
        'most', 'least', 'top', 'bottom', 'maximum', 'minimum',
        'more than', 'less than', 'greater', 'smaller', 'rank', 'position'
    ]
    
    has_comparison = any(keyword in sentence_lower for keyword in comparison_keywords)
    
    # 하이라이트 셀이 여러 개인 경우 비교 가능
    if len(highlighted_cells) >= 2 and has_comparison:
        inference_cases.append({
            'type': 'logical_comparison',
            'description': '셀 간 비교 연산'
        })
    
    return inference_cases


def analyze_inference_requirement(data_file):
    """
    추론 요구 사항을 분석합니다.
    
    Args:
        data_file: JSONL 파일 경로
        
    Returns:
        dict: 분석 결과
    """
    total_examples = 0
    examples_with_inference = 0
    
    inference_types = {
        'numerical_ordinal': 0,
        'numerical_text': 0,
        'temporal_comparison': 0,
        'logical_comparison': 0
    }
    
    all_inference_cases = []
    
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
                
                if not highlighted_cells or not sentence_annotations:
                    continue
                
                for ann in sentence_annotations:
                    final_sentence = ann.get("final_sentence", "")
                    if not final_sentence:
                        continue
                    
                    total_examples += 1
                    has_inference = False
                    
                    # 수치적 추론
                    numerical_cases = detect_numerical_inference(table, highlighted_cells, final_sentence)
                    if numerical_cases:
                        has_inference = True
                        for case in numerical_cases:
                            inference_types[case['type']] += 1
                            all_inference_cases.append(case)
                    
                    # 시간적 추론
                    temporal_cases = detect_temporal_inference(table, highlighted_cells, final_sentence)
                    if temporal_cases:
                        has_inference = True
                        for case in temporal_cases:
                            inference_types[case['type']] += 1
                            all_inference_cases.append(case)
                    
                    # 논리적 추론
                    logical_cases = detect_logical_inference(table, highlighted_cells, final_sentence)
                    if logical_cases:
                        has_inference = True
                        for case in logical_cases:
                            inference_types[case['type']] += 1
                            all_inference_cases.append(case)
                    
                    if has_inference:
                        examples_with_inference += 1
                    
            except json.JSONDecodeError as e:
                print(f"경고: {line_num}번째 줄 JSON 파싱 오류: {e}")
                continue
            except Exception as e:
                print(f"경고: {line_num}번째 줄 처리 오류: {e}")
                continue
    
    if total_examples == 0:
        return None
    
    return {
        'total_examples': total_examples,
        'examples_with_inference': examples_with_inference,
        'inference_types': inference_types,
        'all_inference_cases': all_inference_cases
    }


def main():
    """메인 함수"""
    data_file = "totto_data/totto_train_data.jsonl"
    
    print("=" * 60)
    print("추론 요구 문장 분석")
    print("=" * 60)
    print()
    
    results = analyze_inference_requirement(data_file)
    
    if results is None:
        print("분석할 데이터가 없습니다.")
        return
    
    total_examples = results['total_examples']
    examples_with_inference = results['examples_with_inference']
    inference_ratio = (examples_with_inference / total_examples * 100) if total_examples > 0 else 0
    
    # 1. 추론 요구 통계
    print("1. 추론 요구 통계")
    print("-" * 60)
    print(f"  추론 필요 문장:            {examples_with_inference:>8} ({inference_ratio:>5.2f}%)")
    print(f"  전체 예제:                 {total_examples:>8}")
    print()
    
    # 2. 추론 유형별 통계
    print("2. 추론 유형별 통계")
    print("-" * 60)
    inference_types = results['inference_types']
    type_names = {
        'numerical_ordinal': '수치적 추론 (서수 변환)',
        'numerical_text': '수치적 추론 (텍스트 변환)',
        'temporal_comparison': '시간적 추론 (날짜/기간)',
        'logical_comparison': '논리적 추론 (비교 연산)'
    }
    
    for inf_type, count in inference_types.items():
        ratio = (count / total_examples * 100) if total_examples > 0 else 0
        type_name = type_names.get(inf_type, inf_type)
        print(f"  {type_name:30} {count:>8} ({ratio:>5.2f}%)")
    print()
    
    print("=" * 60)
    print("분석 완료")
    print("=" * 60)
    
    # 결과 저장
    os.makedirs("EDA/results", exist_ok=True)
    
    # CSV 저장
    csv_path = "EDA/results/10_inference_requirement_analysis.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["항목", "값"])
        writer.writerow(["전체 예제", total_examples])
        writer.writerow(["추론 필요 문장", examples_with_inference])
        writer.writerow(["추론 필요 비율(%)", f"{inference_ratio:.2f}"])
        writer.writerow([])
        writer.writerow(["추론 유형", "개수", "비율(%)"])
        for inf_type, count in inference_types.items():
            ratio = (count / total_examples * 100) if total_examples > 0 else 0
            type_name = type_names.get(inf_type, inf_type)
            writer.writerow([type_name, count, f"{ratio:.2f}"])
    print(f"\n결과가 저장되었습니다: {csv_path}")
    
    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. 추론 필요 여부 파이 차트
    ax1 = axes[0]
    labels = ['추론 필요', '추론 불필요']
    sizes = [examples_with_inference, total_examples - examples_with_inference]
    colors = ['#1f77b4', '#ff7f0e']
    ax1.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)
    ax1.set_title('추론 요구 문장 분포', fontsize=12, fontweight='bold')
    
    # 2. 추론 유형별 막대 그래프
    ax2 = axes[1]
    inf_labels = [type_names.get(k, k) for k in inference_types.keys() if inference_types[k] > 0]
    inf_counts = [inference_types[k] for k in inference_types.keys() if inference_types[k] > 0]
    
    if inf_labels:
        colors_bar = ['#2ca02c', '#d62728', '#9467bd', '#8c564b']
        bars = ax2.barh(inf_labels, inf_counts, color=colors_bar[:len(inf_labels)])
        ax2.set_xlabel('빈도', fontsize=11)
        ax2.set_ylabel('추론 유형', fontsize=11)
        ax2.set_title('추론 유형별 분포', fontsize=12, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        
        # 값 표시
        for bar, count in zip(bars, inf_counts):
            ax2.text(count, bar.get_y() + bar.get_height()/2,
                    f' {count}',
                    ha='left', va='center')
    
    plt.tight_layout()
    plot_path = "EDA/results/10_inference_requirement_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"시각화가 저장되었습니다: {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()

