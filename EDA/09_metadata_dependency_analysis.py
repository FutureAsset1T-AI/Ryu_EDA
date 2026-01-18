#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
메타데이터 의존성 분석

문장 생성 시 페이지 제목이나 상위 메타데이터를 참조해야 하는 경우를 분석합니다.
메타데이터 의존성이 높다면 모델이 표 외부 정보를 활용하는 능력이 중요합니다.

분석 내용:
    1. 메타데이터 의존성: final_sentence에 page_title이나 section_title의 
       단어가 포함되어 있는지 확인
    2. 의존성 강도: 메타데이터 단어가 final_sentence에 얼마나 포함되는지 비율 계산

사용 데이터:
    - totto_data/totto_train_data.jsonl

출력 형식:
    - 메타데이터 의존성 통계
    - 의존성 강도 분포
    - 시각화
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


def extract_words(text):
    """
    텍스트에서 단어를 추출합니다 (소문자로 변환).
    
    Args:
        text: 입력 텍스트
        
    Returns:
        set: 단어 집합
    """
    if not text or not isinstance(text, str):
        return set()
    
    # 알파벳과 숫자로 구성된 단어 추출
    words = re.findall(r'\b\w+\b', text.lower())
    return set(words)


def analyze_metadata_dependency(data_file):
    """
    메타데이터 의존성을 분석합니다.
    
    Args:
        data_file: JSONL 파일 경로
        
    Returns:
        dict: 분석 결과
    """
    metadata_dependent = 0  # 메타데이터 의존적인 문장 개수
    page_title_dependent = 0  # page_title 의존
    section_title_dependent = 0  # section_title 의존
    both_dependent = 0  # 둘 다 의존
    
    dependency_ratios = []  # 메타데이터 단어가 문장에 포함된 비율
    page_title_ratios = []
    section_title_ratios = []
    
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
                
                page_title = data.get("table_page_title", "")
                section_title = data.get("table_section_title", "")
                sentence_annotations = data.get("sentence_annotations", [])
                
                if not sentence_annotations:
                    continue
                
                # 메타데이터 단어 추출
                page_title_words = extract_words(page_title)
                section_title_words = extract_words(section_title)
                metadata_words = page_title_words | section_title_words
                
                if not metadata_words:
                    continue
                
                # 각 문장 어노테이션에 대해 분석
                for ann in sentence_annotations:
                    final_sentence = ann.get("final_sentence", "")
                    if not final_sentence:
                        continue
                    
                    sentence_words = extract_words(final_sentence)
                    
                    # 메타데이터 의존성 확인
                    has_page_title = bool(page_title_words & sentence_words)
                    has_section_title = bool(section_title_words & sentence_words)
                    has_metadata = bool(metadata_words & sentence_words)
                    
                    if has_metadata:
                        metadata_dependent += 1
                        
                        if has_page_title:
                            page_title_dependent += 1
                        if has_section_title:
                            section_title_dependent += 1
                        if has_page_title and has_section_title:
                            both_dependent += 1
                        
                        # 의존성 강도 계산
                        overlap = len(metadata_words & sentence_words)
                        ratio = overlap / len(metadata_words) if metadata_words else 0.0
                        dependency_ratios.append(ratio)
                        
                        if page_title_words:
                            page_overlap = len(page_title_words & sentence_words)
                            page_ratio = page_overlap / len(page_title_words)
                            page_title_ratios.append(page_ratio)
                        
                        if section_title_words:
                            section_overlap = len(section_title_words & sentence_words)
                            section_ratio = section_overlap / len(section_title_words)
                            section_title_ratios.append(section_ratio)
                    
            except json.JSONDecodeError as e:
                print(f"경고: {line_num}번째 줄 JSON 파싱 오류: {e}")
                continue
            except Exception as e:
                print(f"경고: {line_num}번째 줄 처리 오류: {e}")
                continue
    
    if total_examples == 0:
        return None
    
    return {
        'metadata_dependent': metadata_dependent,
        'page_title_dependent': page_title_dependent,
        'section_title_dependent': section_title_dependent,
        'both_dependent': both_dependent,
        'dependency_ratios': dependency_ratios,
        'page_title_ratios': page_title_ratios,
        'section_title_ratios': section_title_ratios,
        'total_examples': total_examples
    }


def print_statistics(name, values):
    """통계값을 출력합니다."""
    if not values:
        print(f"  데이터 없음")
        return
    
    print(f"  최소값:     {min(values):>6.4f}")
    print(f"  최대값:     {max(values):>6.4f}")
    print(f"  평균값:     {statistics.mean(values):>6.4f}")
    print(f"  중앙값:     {statistics.median(values):>6.4f}")
    if len(values) > 1:
        print(f"  표준편차:   {statistics.stdev(values):>6.4f}")


def main():
    """메인 함수"""
    data_file = "totto_data/totto_train_data.jsonl"
    
    print("=" * 60)
    print("메타데이터 의존성 분석")
    print("=" * 60)
    print()
    
    results = analyze_metadata_dependency(data_file)
    
    if results is None:
        print("분석할 데이터가 없습니다.")
        return
    
    total_examples = results['total_examples']
    
    # 1. 메타데이터 의존성 통계
    print("1. 메타데이터 의존성 통계")
    print("-" * 60)
    metadata_dep_ratio = (results['metadata_dependent'] / total_examples * 100) if total_examples > 0 else 0
    page_dep_ratio = (results['page_title_dependent'] / total_examples * 100) if total_examples > 0 else 0
    section_dep_ratio = (results['section_title_dependent'] / total_examples * 100) if total_examples > 0 else 0
    both_dep_ratio = (results['both_dependent'] / total_examples * 100) if total_examples > 0 else 0
    
    print(f"  메타데이터 의존 문장:      {results['metadata_dependent']:>8} ({metadata_dep_ratio:>5.2f}%)")
    print(f"  page_title 의존:           {results['page_title_dependent']:>8} ({page_dep_ratio:>5.2f}%)")
    print(f"  section_title 의존:        {results['section_title_dependent']:>8} ({section_dep_ratio:>5.2f}%)")
    print(f"  둘 다 의존:                {results['both_dependent']:>8} ({both_dep_ratio:>5.2f}%)")
    print(f"  전체 예제:                 {total_examples:>8}")
    print()
    
    # 2. 의존성 강도 분석
    print("2. 의존성 강도 분석")
    print("-" * 60)
    print("메타데이터 단어 포함 비율:")
    print_statistics("의존성 비율", results['dependency_ratios'])
    print()
    
    if results['page_title_ratios']:
        print("page_title 단어 포함 비율:")
        print_statistics("page_title 비율", results['page_title_ratios'])
        print()
    
    if results['section_title_ratios']:
        print("section_title 단어 포함 비율:")
        print_statistics("section_title 비율", results['section_title_ratios'])
        print()
    
    print("=" * 60)
    print("분석 완료")
    print("=" * 60)
    
    # 결과 저장
    os.makedirs("EDA/results", exist_ok=True)
    
    # CSV 저장
    csv_path = "EDA/results/09_metadata_dependency_analysis.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["항목", "값"])
        writer.writerow(["전체 예제", total_examples])
        writer.writerow(["메타데이터 의존 문장", results['metadata_dependent']])
        writer.writerow(["메타데이터 의존 비율(%)", f"{metadata_dep_ratio:.2f}"])
        writer.writerow(["page_title 의존", results['page_title_dependent']])
        writer.writerow(["page_title 의존 비율(%)", f"{page_dep_ratio:.2f}"])
        writer.writerow(["section_title 의존", results['section_title_dependent']])
        writer.writerow(["section_title 의존 비율(%)", f"{section_dep_ratio:.2f}"])
        writer.writerow(["둘 다 의존", results['both_dependent']])
        writer.writerow(["둘 다 의존 비율(%)", f"{both_dep_ratio:.2f}"])
        writer.writerow([])
        if results['dependency_ratios']:
            writer.writerow(["의존성 비율 - 최소값", f"{min(results['dependency_ratios']):.4f}"])
            writer.writerow(["의존성 비율 - 최대값", f"{max(results['dependency_ratios']):.4f}"])
            writer.writerow(["의존성 비율 - 평균값", f"{statistics.mean(results['dependency_ratios']):.4f}"])
            writer.writerow(["의존성 비율 - 중앙값", f"{statistics.median(results['dependency_ratios']):.4f}"])
            if len(results['dependency_ratios']) > 1:
                writer.writerow(["의존성 비율 - 표준편차", f"{statistics.stdev(results['dependency_ratios']):.4f}"])
    print(f"\n결과가 저장되었습니다: {csv_path}")
    
    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. 의존성 분포 파이 차트
    ax1 = axes[0]
    dependent = results['metadata_dependent']
    independent = total_examples - dependent
    labels = ['메타데이터 의존', '메타데이터 독립']
    sizes = [dependent, independent]
    colors = ['#1f77b4', '#ff7f0e']
    ax1.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)
    ax1.set_title('메타데이터 의존성 분포', fontsize=12, fontweight='bold')
    
    # 2. 의존성 강도 분포 히스토그램
    ax2 = axes[1]
    if results['dependency_ratios']:
        ax2.hist(results['dependency_ratios'], bins=50, edgecolor='black', alpha=0.7, color='#2ca02c')
        ax2.set_xlabel('메타데이터 단어 포함 비율', fontsize=11)
        ax2.set_ylabel('빈도', fontsize=11)
        ax2.set_title('메타데이터 의존성 강도 분포', fontsize=12, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        ax2.axvline(statistics.mean(results['dependency_ratios']), color='red',
                   linestyle='--', linewidth=2, 
                   label=f'평균: {statistics.mean(results["dependency_ratios"]):.3f}')
        ax2.legend()
    
    plt.tight_layout()
    plot_path = "EDA/results/09_metadata_dependency_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"시각화가 저장되었습니다: {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()

