#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
어휘 중복도 및 충실도(Faithfulness) 분석

이 스크립트는 표의 데이터가 문장에 얼마나 직접적으로 반영되는지 확인합니다.
하이라이트된 셀의 정보가 final_sentence에 얼마나 포함되어 있는지 분석하고,
추론이 필요한 사례를 탐지합니다.

분석 내용:
    1. Overlap 계산:
       - 하이라이트된 셀에 등장하는 단어 중 final_sentence에 포함된 비율
       - Jaccard 유사도 계산
    2. 추론 필요성 확인:
       - 표에는 수치만 있는데 문장에는 서수로 표현된 경우
       - 숫자-텍스트 변환 사례 탐지

사용 데이터:
    - totto_data/totto_train_data.jsonl

출력 형식:
    - 어휘 중복도 통계
    - 추론 필요 사례 샘플
"""

import os
import json
import csv
import statistics
import re
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.family"] = "Malgun Gothic"  # 한글 폰트 설정
plt.rcParams["axes.unicode_minus"] = False  # 마이너스 기호 깨짐 방지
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


def jaccard_similarity(set1, set2):
    """
    두 집합 간의 Jaccard 유사도를 계산합니다.
    
    Args:
        set1, set2: 비교할 집합
        
    Returns:
        float: Jaccard 유사도 (0.0 ~ 1.0)
    """
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
    
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    
    return intersection / union if union > 0 else 0.0


def extract_cell_words(table, highlighted_cells):
    """
    하이라이트된 셀들의 단어를 추출합니다.
    
    Args:
        table: 표 데이터
        highlighted_cells: 하이라이트된 셀 리스트
        
    Returns:
        set: 추출된 단어 집합
    """
    words = set()
    
    for cell in highlighted_cells:
        if isinstance(cell, list) and len(cell) >= 2:
            row_idx, col_idx = cell[0], cell[1]
            
            if row_idx < len(table) and col_idx < len(table[row_idx]):
                cell_data = table[row_idx][col_idx]
                cell_value = cell_data.get('value', '')
                if cell_value:
                    words.update(extract_words(cell_value))
    
    return words


def number_to_ordinal(num_str):
    """
    숫자를 서수로 변환한 형태를 반환합니다.
    예: "1" -> ["first", "1st"], "2" -> ["second", "2nd"]
    """
    try:
        num = int(num_str)
        ordinals = {
            1: ["first", "1st"],
            2: ["second", "2nd"],
            3: ["third", "3rd"],
            4: ["fourth", "4th"],
            5: ["fifth", "5th"],
            6: ["sixth", "6th"],
            7: ["seventh", "7th"],
            8: ["eighth", "8th"],
            9: ["ninth", "9th"],
            10: ["tenth", "10th"]
        }
        return ordinals.get(num, [])
    except:
        return []


def detect_inference_cases(table, highlighted_cells, final_sentence):
    """
    추론이 필요한 사례를 탐지합니다.
    
    Args:
        table: 표 데이터
        highlighted_cells: 하이라이트된 셀 리스트
        final_sentence: 최종 문장
        
    Returns:
        list: 추론 사례 리스트
    """
    inference_cases = []
    sentence_words = extract_words(final_sentence)
    
    for cell in highlighted_cells:
        if isinstance(cell, list) and len(cell) >= 2:
            row_idx, col_idx = cell[0], cell[1]
            
            if row_idx < len(table) and col_idx < len(table[row_idx]):
                cell_data = table[row_idx][col_idx]
                cell_value = cell_data.get('value', '').strip()
                
                # 숫자만 있는 경우
                if cell_value and re.match(r'^\d+$', cell_value):
                    # 서수로 변환된 형태가 문장에 있는지 확인
                    ordinals = number_to_ordinal(cell_value)
                    for ordinal in ordinals:
                        if ordinal in sentence_words:
                            inference_cases.append({
                                'cell_value': cell_value,
                                'sentence_form': ordinal,
                                'type': 'number_to_ordinal'
                            })
                            break
    
    return inference_cases


def analyze_vocabulary_faithfulness(data_file):
    """
    어휘 중복도 및 충실도를 분석합니다.
    
    Args:
        data_file: JSONL 파일 경로
        
    Returns:
        dict: 분석 결과
    """
    overlap_ratios = []
    jaccard_similarities = []
    inference_cases_all = []
    examples_with_inference = 0
    
    if not os.path.exists(data_file):
        print(f"오류: {data_file} 파일을 찾을 수 없습니다.")
        return None
    
    with open(data_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
                table = data.get('table', [])
                highlighted_cells = data.get('highlighted_cells', [])
                sentence_annotations = data.get('sentence_annotations', [])
                
                if not highlighted_cells or not sentence_annotations:
                    continue
                
                # 하이라이트 셀 단어 추출
                cell_words = extract_cell_words(table, highlighted_cells)
                
                if not cell_words:
                    continue
                
                # 각 문장 어노테이션에 대해 분석
                for ann in sentence_annotations:
                    final_sentence = ann.get('final_sentence', '')
                    if not final_sentence:
                        continue
                    
                    sentence_words = extract_words(final_sentence)
                    
                    # Overlap 계산
                    overlap = len(cell_words & sentence_words)
                    overlap_ratio = overlap / len(cell_words) if cell_words else 0.0
                    overlap_ratios.append(overlap_ratio)
                    
                    # Jaccard 유사도
                    jaccard = jaccard_similarity(cell_words, sentence_words)
                    jaccard_similarities.append(jaccard)
                    
                    # 추론 필요성 확인
                    inference_cases = detect_inference_cases(table, highlighted_cells, final_sentence)
                    if inference_cases:
                        examples_with_inference += 1
                        inference_cases_all.extend(inference_cases)
                    
            except json.JSONDecodeError as e:
                print(f"경고: {line_num}번째 줄 JSON 파싱 오류: {e}")
                continue
            except Exception as e:
                print(f"경고: {line_num}번째 줄 처리 오류: {e}")
                continue
    
    if not overlap_ratios:
        return None
    
    return {
        'overlap_ratios': overlap_ratios,
        'jaccard_similarities': jaccard_similarities,
        'inference_cases': inference_cases_all,
        'examples_with_inference': examples_with_inference,
        'total_examples': len(overlap_ratios)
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
    print("어휘 중복도 및 충실도(Faithfulness) 분석")
    print("=" * 60)
    print()
    
    results = analyze_vocabulary_faithfulness(data_file)
    
    if results is None:
        print("분석할 데이터가 없습니다.")
        return
    
    # 1. Overlap 계산
    print("1. 어휘 중복도 분석")
    print("-" * 60)
    
    print("하이라이트 셀 단어 중 final_sentence에 포함된 비율:")
    print_statistics("Overlap 비율", results['overlap_ratios'])
    print()
    
    print("Jaccard 유사도 (하이라이트 셀 단어 vs final_sentence 단어):")
    print_statistics("Jaccard 유사도", results['jaccard_similarities'])
    print()
    
    # 2. 추론 필요성 확인
    print("2. 추론 필요성 확인")
    print("-" * 60)
    
    total_examples = results['total_examples']
    inference_ratio = (results['examples_with_inference'] / total_examples * 100) if total_examples > 0 else 0
    
    print(f"  추론이 필요한 예제:      {results['examples_with_inference']:>6} ({inference_ratio:>5.2f}%)")
    print(f"  전체 예제:               {total_examples:>6}")
    print(f"  탐지된 추론 사례:        {len(results['inference_cases']):>6}")
    print()
    
    # 추론 사례 샘플 출력
    if results['inference_cases']:
        print("추론 사례 샘플 (최대 5개):")
        print("-" * 60)
        for i, case in enumerate(results['inference_cases'][:5], 1):
            print(f"  {i}. 셀 값: '{case['cell_value']}' → 문장 표현: '{case['sentence_form']}' ({case['type']})")
        print()
    
    print("=" * 60)
    print("분석 완료")
    print("=" * 60)
    
    # 결과 저장
    os.makedirs("EDA/results", exist_ok=True)
    
    # CSV 저장
    csv_path = "EDA/results/05_vocabulary_faithfulness_analysis.csv"
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['항목', '값'])
        writer.writerow(['Overlap 비율 - 최소값', f"{min(results['overlap_ratios']):.4f}"])
        writer.writerow(['Overlap 비율 - 최대값', f"{max(results['overlap_ratios']):.4f}"])
        writer.writerow(['Overlap 비율 - 평균값', f"{statistics.mean(results['overlap_ratios']):.4f}"])
        writer.writerow(['Overlap 비율 - 중앙값', f"{statistics.median(results['overlap_ratios']):.4f}"])
        if len(results['overlap_ratios']) > 1:
            writer.writerow(['Overlap 비율 - 표준편차', f"{statistics.stdev(results['overlap_ratios']):.4f}"])
        writer.writerow(['Jaccard 유사도 - 최소값', f"{min(results['jaccard_similarities']):.4f}"])
        writer.writerow(['Jaccard 유사도 - 최대값', f"{max(results['jaccard_similarities']):.4f}"])
        writer.writerow(['Jaccard 유사도 - 평균값', f"{statistics.mean(results['jaccard_similarities']):.4f}"])
        writer.writerow(['Jaccard 유사도 - 중앙값', f"{statistics.median(results['jaccard_similarities']):.4f}"])
        if len(results['jaccard_similarities']) > 1:
            writer.writerow(['Jaccard 유사도 - 표준편차', f"{statistics.stdev(results['jaccard_similarities']):.4f}"])
        writer.writerow(['추론이 필요한 예제', results['examples_with_inference']])
        writer.writerow(['전체 예제', total_examples])
        writer.writerow(['추론 필요 비율(%)', f"{inference_ratio:.2f}"])
        writer.writerow(['탐지된 추론 사례', len(results['inference_cases'])])
    
    # 추론 사례 CSV 저장
    if results['inference_cases']:
        inference_csv_path = "EDA/results/05_inference_cases.csv"
        with open(inference_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['셀 값', '문장 표현', '타입'])
            for case in results['inference_cases']:
                writer.writerow([case['cell_value'], case['sentence_form'], case['type']])
        print(f"추론 사례가 저장되었습니다: {inference_csv_path}")
    
    print(f"\n결과가 저장되었습니다: {csv_path}")
    
    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Overlap 비율 분포 (0-1 범위이므로 50개 bins 사용)
    ax1 = axes[0]
    ax1.hist(results['overlap_ratios'], bins=50, edgecolor='black', alpha=0.7, color='#1f77b4')
    ax1.set_xlabel('Overlap 비율', fontsize=11)
    ax1.set_ylabel('빈도', fontsize=11)
    ax1.set_title('하이라이트 셀 단어와 final_sentence의 Overlap 비율 분포', fontsize=12, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    ax1.axvline(statistics.mean(results['overlap_ratios']), color='red', 
               linestyle='--', linewidth=2, label=f'평균: {statistics.mean(results["overlap_ratios"]):.3f}')
    ax1.legend()
    
    # 2. Jaccard 유사도 분포 (0-1 범위이므로 50개 bins 사용)
    ax2 = axes[1]
    ax2.hist(results['jaccard_similarities'], bins=50, edgecolor='black', alpha=0.7, color='#ff7f0e')
    ax2.set_xlabel('Jaccard 유사도', fontsize=11)
    ax2.set_ylabel('빈도', fontsize=11)
    ax2.set_title('하이라이트 셀 단어와 final_sentence의 Jaccard 유사도 분포', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    ax2.axvline(statistics.mean(results['jaccard_similarities']), color='red',
               linestyle='--', linewidth=2, label=f'평균: {statistics.mean(results["jaccard_similarities"]):.3f}')
    ax2.legend()
    
    plt.tight_layout()
    plot_path = "EDA/results/05_vocabulary_faithfulness_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"시각화가 저장되었습니다: {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()

