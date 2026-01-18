#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
표(Table)의 기하학적 복잡도 분석

이 스크립트는 표의 크기와 병합 셀의 분포를 분석하여 모델이 처리해야 할 문맥의 양을 파악합니다.
표가 지나치게 클 경우 모델 입력 제한(Token Limit)을 어떻게 설정할지 결정하는 근거가 됩니다.

분석 내용:
    1. 표 크기 측정: 원본 표의 행(Row) 개수와 열(Column) 개수 분포
    2. 병합 셀 분석: column_span이나 row_span이 1보다 큰 셀의 빈도
    3. 병합 셀이 있는 표의 비율

사용 데이터:
    - totto_data/totto_train_data.jsonl

출력 형식:
    - 행/열 개수 통계 (최소, 최대, 평균, 중앙값, 표준편차)
    - 병합 셀 통계
    - 분포 히스토그램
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


def analyze_table_complexity(data_file):
    """
    표의 기하학적 복잡도를 분석합니다.
    
    Args:
        data_file: JSONL 파일 경로
        
    Returns:
        dict: 분석 결과
    """
    row_counts = []
    col_counts = []
    tables_with_merged_cells = 0
    total_merged_cells = 0
    total_cells = 0
    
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
                
                if not table:
                    continue
                
                # 표 크기 측정
                num_rows = len(table)
                num_cols = len(table[0]) if table else 0
                
                row_counts.append(num_rows)
                col_counts.append(num_cols)
                
                # 병합 셀 분석
                has_merged_cell = False
                for row in table:
                    for cell in row:
                        total_cells += 1
                        col_span = cell.get('column_span', 1)
                        row_span = cell.get('row_span', 1)
                        
                        if col_span > 1 or row_span > 1:
                            total_merged_cells += 1
                            has_merged_cell = True
                
                if has_merged_cell:
                    tables_with_merged_cells += 1
                    
            except json.JSONDecodeError as e:
                print(f"경고: {line_num}번째 줄 JSON 파싱 오류: {e}")
                continue
            except Exception as e:
                print(f"경고: {line_num}번째 줄 처리 오류: {e}")
                continue
    
    if not row_counts:
        return None
    
    return {
        'row_counts': row_counts,
        'col_counts': col_counts,
        'total_tables': len(row_counts),
        'tables_with_merged_cells': tables_with_merged_cells,
        'total_merged_cells': total_merged_cells,
        'total_cells': total_cells
    }


def print_statistics(name, values):
    """통계값을 출력합니다."""
    print(f"  최소값:     {min(values):>6}")
    print(f"  최대값:     {max(values):>6}")
    print(f"  평균값:     {statistics.mean(values):>6.2f}")
    print(f"  중앙값:     {statistics.median(values):>6.2f}")
    if len(values) > 1:
        print(f"  표준편차:   {statistics.stdev(values):>6.2f}")


def print_histogram(name, values, max_bars=50):
    """히스토그램을 출력합니다."""
    count_dist = Counter(values)
    max_count = max(count_dist.values()) if count_dist else 1
    
    print(f"\n{name} 분포:")
    for val in sorted(count_dist.keys()):
        bar_length = int((count_dist[val] / max_count) * max_bars)
        bar = '█' * bar_length
        print(f"  {val:>3}: {count_dist[val]:>4}개 {bar}")


def main():
    """메인 함수"""
    data_file = "totto_data/totto_train_data.jsonl"
    
    print("=" * 60)
    print("표(Table)의 기하학적 복잡도 분석")
    print("=" * 60)
    print()
    
    results = analyze_table_complexity(data_file)
    
    if results is None:
        print("분석할 데이터가 없습니다.")
        return
    
    # 1. 표 크기 통계
    print("1. 표 크기 통계")
    print("-" * 60)
    print("행(Row) 개수:")
    print_statistics("행", results['row_counts'])
    print()
    print("열(Column) 개수:")
    print_statistics("열", results['col_counts'])
    print()
    
    # 2. 병합 셀 분석
    print("2. 병합 셀 분석")
    print("-" * 60)
    total_tables = results['total_tables']
    merged_ratio = (results['tables_with_merged_cells'] / total_tables * 100) if total_tables > 0 else 0
    cell_merged_ratio = (results['total_merged_cells'] / results['total_cells'] * 100) if results['total_cells'] > 0 else 0
    
    print(f"  병합 셀이 있는 표:      {results['tables_with_merged_cells']:>6} ({merged_ratio:>5.2f}%)")
    print(f"  전체 표 개수:            {total_tables:>6}")
    print(f"  병합 셀 개수:            {results['total_merged_cells']:>6}")
    print(f"  전체 셀 개수:            {results['total_cells']:>6}")
    print(f"  병합 셀 비율:            {cell_merged_ratio:>6.2f}%")
    print()
    
    # 3. 분포 히스토그램
    print("3. 분포 히스토그램")
    print("-" * 60)
    print_histogram("행 개수", results['row_counts'])
    print()
    print_histogram("열 개수", results['col_counts'])
    print()
    
    print("=" * 60)
    print("분석 완료")
    print("=" * 60)
    
    # 결과 저장
    os.makedirs("EDA/results", exist_ok=True)
    
    # CSV 저장
    csv_path = "EDA/results/03_table_complexity_analysis.csv"
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['항목', '값'])
        writer.writerow(['행 개수 - 최소값', min(results['row_counts'])])
        writer.writerow(['행 개수 - 최대값', max(results['row_counts'])])
        writer.writerow(['행 개수 - 평균값', f"{statistics.mean(results['row_counts']):.2f}"])
        writer.writerow(['행 개수 - 중앙값', f"{statistics.median(results['row_counts']):.2f}"])
        if len(results['row_counts']) > 1:
            writer.writerow(['행 개수 - 표준편차', f"{statistics.stdev(results['row_counts']):.2f}"])
        writer.writerow(['열 개수 - 최소값', min(results['col_counts'])])
        writer.writerow(['열 개수 - 최대값', max(results['col_counts'])])
        writer.writerow(['열 개수 - 평균값', f"{statistics.mean(results['col_counts']):.2f}"])
        writer.writerow(['열 개수 - 중앙값', f"{statistics.median(results['col_counts']):.2f}"])
        if len(results['col_counts']) > 1:
            writer.writerow(['열 개수 - 표준편차', f"{statistics.stdev(results['col_counts']):.2f}"])
        writer.writerow(['병합 셀이 있는 표', results['tables_with_merged_cells']])
        writer.writerow(['전체 표 개수', total_tables])
        writer.writerow(['병합 셀 개수', results['total_merged_cells']])
        writer.writerow(['전체 셀 개수', results['total_cells']])
        writer.writerow(['병합 셀 비율(%)', f"{cell_merged_ratio:.2f}"])
    print(f"\n결과가 저장되었습니다: {csv_path}")
    
    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. 행 개수 분포
    ax1 = axes[0]
    row_counts = results['row_counts']
    max_row = max(row_counts)
    min_row = min(row_counts)
    
    if max_row <= 50:
        bins = max_row - min_row + 1
        ax1.hist(row_counts, bins=bins, edgecolor='black', alpha=0.7, color='#1f77b4')
        ax1.set_xlabel('행 개수', fontsize=11)
        ax1.set_ylabel('빈도', fontsize=11)
        ax1.set_title('표 행 개수 분포', fontsize=12, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
    elif max_row <= 200:
        # 1-50: 1개씩, 51-200: 5개씩
        bins_list = list(range(min_row, min(51, max_row + 1)))
        if max_row > 50:
            bins_list.extend(range(51, max_row + 1, 5))
            if bins_list[-1] < max_row:
                bins_list.append(max_row)
        ax1.hist(row_counts, bins=bins_list, edgecolor='black', alpha=0.7, color='#1f77b4')
        ax1.set_xlabel('행 개수', fontsize=11)
        ax1.set_ylabel('빈도', fontsize=11)
        ax1.set_title('표 행 개수 분포', fontsize=12, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
    else:
        # 로그 스케일 사용
        log_counts = [np.log10(max(1, c)) for c in row_counts]
        ax1.hist(log_counts, bins=50, edgecolor='black', alpha=0.7, color='#1f77b4')
        ax1.set_xlabel('행 개수 (로그 스케일)', fontsize=11)
        ax1.set_ylabel('빈도', fontsize=11)
        ax1.set_title('표 행 개수 분포', fontsize=12, fontweight='bold')
        tick_values = [x for x in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000] if x <= max_row]
        ax1.set_xticks([np.log10(x) for x in tick_values])
        ax1.set_xticklabels([str(x) for x in tick_values])
        ax1.grid(axis='y', alpha=0.3)
    
    # 2. 열 개수 분포
    ax2 = axes[1]
    col_counts = results['col_counts']
    max_col = max(col_counts)
    min_col = min(col_counts)
    
    if max_col <= 50:
        bins = max_col - min_col + 1
        ax2.hist(col_counts, bins=bins, edgecolor='black', alpha=0.7, color='#ff7f0e')
        ax2.set_xlabel('열 개수', fontsize=11)
        ax2.set_ylabel('빈도', fontsize=11)
        ax2.set_title('표 열 개수 분포', fontsize=12, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
    elif max_col <= 200:
        # 1-50: 1개씩, 51-200: 5개씩
        bins_list = list(range(min_col, min(51, max_col + 1)))
        if max_col > 50:
            bins_list.extend(range(51, max_col + 1, 5))
            if bins_list[-1] < max_col:
                bins_list.append(max_col)
        ax2.hist(col_counts, bins=bins_list, edgecolor='black', alpha=0.7, color='#ff7f0e')
        ax2.set_xlabel('열 개수', fontsize=11)
        ax2.set_ylabel('빈도', fontsize=11)
        ax2.set_title('표 열 개수 분포', fontsize=12, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
    else:
        # 로그 스케일 사용
        log_counts = [np.log10(max(1, c)) for c in col_counts]
        ax2.hist(log_counts, bins=50, edgecolor='black', alpha=0.7, color='#ff7f0e')
        ax2.set_xlabel('열 개수 (로그 스케일)', fontsize=11)
        ax2.set_ylabel('빈도', fontsize=11)
        ax2.set_title('표 열 개수 분포', fontsize=12, fontweight='bold')
        tick_values = [x for x in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000] if x <= max_col]
        ax2.set_xticks([np.log10(x) for x in tick_values])
        ax2.set_xticklabels([str(x) for x in tick_values])
        ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plot_path = "EDA/results/03_table_complexity_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"시각화가 저장되었습니다: {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()

