#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
하이라이트 셀 간의 '거리' 및 '연결성' 분석

모델이 표 내부에서 멀리 떨어진 정보들을 얼마나 잘 엮어내야 하는지 파악하는 분석입니다.

분석 내용:
    1. 셀 간 최대 거리: 하이라이트된 셀들 사이의 행(Row) 차이와 열(Column) 차이의 최대값을 계산합니다.
    2. 문맥적 인접성: 하이라이트된 셀들이 서로 붙어 있는지(Cluster), 
       아니면 표 전체에 산만하게 퍼져 있는지 확인합니다.

사용 데이터:
    - totto_data/totto_train_data.jsonl

출력 형식:
    - 셀 간 거리 통계
    - 인접성 분포
    - 시각화
"""

import os
import json
import csv
import statistics
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
from collections import Counter


def calculate_cell_distances(highlighted_cells):
    """
    하이라이트된 셀들 간의 거리를 계산합니다.
    
    Args:
        highlighted_cells: 하이라이트된 셀 리스트 [[row, col], ...]
        
    Returns:
        dict: 거리 통계
    """
    if len(highlighted_cells) < 2:
        return {
            'max_row_distance': 0,
            'max_col_distance': 0,
            'max_manhattan_distance': 0,
            'avg_row_distance': 0,
            'avg_col_distance': 0
        }
    
    row_distances = []
    col_distances = []
    manhattan_distances = []
    
    for i in range(len(highlighted_cells)):
        for j in range(i + 1, len(highlighted_cells)):
            cell1 = highlighted_cells[i]
            cell2 = highlighted_cells[j]
            
            if isinstance(cell1, list) and len(cell1) >= 2 and \
               isinstance(cell2, list) and len(cell2) >= 2:
                row1, col1 = cell1[0], cell1[1]
                row2, col2 = cell2[0], cell2[1]
                
                row_dist = abs(row1 - row2)
                col_dist = abs(col1 - col2)
                manhattan_dist = row_dist + col_dist
                
                row_distances.append(row_dist)
                col_distances.append(col_dist)
                manhattan_distances.append(manhattan_dist)
    
    if not row_distances:
        return {
            'max_row_distance': 0,
            'max_col_distance': 0,
            'max_manhattan_distance': 0,
            'avg_row_distance': 0,
            'avg_col_distance': 0
        }
    
    return {
        'max_row_distance': max(row_distances),
        'max_col_distance': max(col_distances),
        'max_manhattan_distance': max(manhattan_distances),
        'avg_row_distance': statistics.mean(row_distances),
        'avg_col_distance': statistics.mean(col_distances)
    }


def analyze_connectivity(highlighted_cells):
    """
    하이라이트된 셀들의 연결성을 분석합니다.
    
    Args:
        highlighted_cells: 하이라이트된 셀 리스트
        
    Returns:
        str: 'cluster' (인접), 'scattered' (분산)
    """
    if len(highlighted_cells) < 2:
        return 'single'
    
    # 모든 셀의 좌표
    cells = [(c[0], c[1]) for c in highlighted_cells if isinstance(c, list) and len(c) >= 2]
    
    if len(cells) < 2:
        return 'single'
    
    # 인접한 셀의 비율 계산 (Manhattan distance <= 1)
    adjacent_pairs = 0
    total_pairs = 0
    
    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            row1, col1 = cells[i]
            row2, col2 = cells[j]
            manhattan_dist = abs(row1 - row2) + abs(col1 - col2)
            
            total_pairs += 1
            if manhattan_dist <= 1:
                adjacent_pairs += 1
    
    # 인접 비율이 50% 이상이면 cluster, 아니면 scattered
    if total_pairs == 0:
        return 'single'
    
    adjacent_ratio = adjacent_pairs / total_pairs
    return 'cluster' if adjacent_ratio >= 0.5 else 'scattered'


def analyze_cell_distance(data_file):
    """
    셀 간 거리 및 연결성을 분석합니다.
    
    Args:
        data_file: JSONL 파일 경로
        
    Returns:
        dict: 분석 결과
    """
    max_row_distances = []
    max_col_distances = []
    max_manhattan_distances = []
    connectivity_types = {'cluster': 0, 'scattered': 0, 'single': 0}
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
                highlighted_cells = data.get("highlighted_cells", [])
                
                if not highlighted_cells:
                    continue
                
                total_examples += 1
                
                # 거리 계산
                distances = calculate_cell_distances(highlighted_cells)
                max_row_distances.append(distances['max_row_distance'])
                max_col_distances.append(distances['max_col_distance'])
                max_manhattan_distances.append(distances['max_manhattan_distance'])
                
                # 연결성 분석
                connectivity = analyze_connectivity(highlighted_cells)
                connectivity_types[connectivity] += 1
                
            except json.JSONDecodeError as e:
                print(f"경고: {line_num}번째 줄 JSON 파싱 오류: {e}")
                continue
            except Exception as e:
                print(f"경고: {line_num}번째 줄 처리 오류: {e}")
                continue
    
    if total_examples == 0:
        return None
    
    return {
        'max_row_distances': max_row_distances,
        'max_col_distances': max_col_distances,
        'max_manhattan_distances': max_manhattan_distances,
        'connectivity_types': connectivity_types,
        'total_examples': total_examples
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
    print("하이라이트 셀 간의 거리 및 연결성 분석")
    print("=" * 60)
    print()
    
    results = analyze_cell_distance(data_file)
    
    if results is None:
        print("분석할 데이터가 없습니다.")
        return
    
    total_examples = results['total_examples']
    
    # 1. 셀 간 최대 거리
    print("1. 셀 간 최대 거리 통계")
    print("-" * 60)
    print("행(Row) 거리:")
    print_statistics("행 거리", results['max_row_distances'])
    print()
    print("열(Column) 거리:")
    print_statistics("열 거리", results['max_col_distances'])
    print()
    print("Manhattan 거리 (행+열):")
    print_statistics("Manhattan 거리", results['max_manhattan_distances'])
    print()
    
    # 2. 연결성 분석
    print("2. 문맥적 인접성 분석")
    print("-" * 60)
    connectivity_types = results['connectivity_types']
    for conn_type, count in connectivity_types.items():
        ratio = (count / total_examples * 100) if total_examples > 0 else 0
        type_name = {'cluster': '인접 (Cluster)', 
                    'scattered': '분산 (Scattered)', 
                    'single': '단일 셀'}.get(conn_type, conn_type)
        print(f"  {type_name:20} {count:>8} ({ratio:>5.2f}%)")
    print()
    
    print("=" * 60)
    print("분석 완료")
    print("=" * 60)
    
    # 결과 저장
    os.makedirs("EDA/results", exist_ok=True)
    
    # CSV 저장
    csv_path = "EDA/results/08_cell_distance_analysis.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["항목", "값"])
        writer.writerow(["전체 예제", total_examples])
        writer.writerow([])
        writer.writerow(["행 거리 - 최소값", min(results['max_row_distances'])])
        writer.writerow(["행 거리 - 최대값", max(results['max_row_distances'])])
        writer.writerow(["행 거리 - 평균값", f"{statistics.mean(results['max_row_distances']):.2f}"])
        writer.writerow(["행 거리 - 중앙값", f"{statistics.median(results['max_row_distances']):.2f}"])
        if len(results['max_row_distances']) > 1:
            writer.writerow(["행 거리 - 표준편차", f"{statistics.stdev(results['max_row_distances']):.2f}"])
        writer.writerow(["열 거리 - 최소값", min(results['max_col_distances'])])
        writer.writerow(["열 거리 - 최대값", max(results['max_col_distances'])])
        writer.writerow(["열 거리 - 평균값", f"{statistics.mean(results['max_col_distances']):.2f}"])
        writer.writerow(["열 거리 - 중앙값", f"{statistics.median(results['max_col_distances']):.2f}"])
        if len(results['max_col_distances']) > 1:
            writer.writerow(["열 거리 - 표준편차", f"{statistics.stdev(results['max_col_distances']):.2f}"])
        writer.writerow(["Manhattan 거리 - 최소값", min(results['max_manhattan_distances'])])
        writer.writerow(["Manhattan 거리 - 최대값", max(results['max_manhattan_distances'])])
        writer.writerow(["Manhattan 거리 - 평균값", f"{statistics.mean(results['max_manhattan_distances']):.2f}"])
        writer.writerow(["Manhattan 거리 - 중앙값", f"{statistics.median(results['max_manhattan_distances']):.2f}"])
        if len(results['max_manhattan_distances']) > 1:
            writer.writerow(["Manhattan 거리 - 표준편차", f"{statistics.stdev(results['max_manhattan_distances']):.2f}"])
        writer.writerow([])
        writer.writerow(["인접성 타입", "개수", "비율(%)"])
        for conn_type, count in connectivity_types.items():
            ratio = (count / total_examples * 100) if total_examples > 0 else 0
            type_name = {'cluster': '인접 (Cluster)', 
                        'scattered': '분산 (Scattered)', 
                        'single': '단일 셀'}.get(conn_type, conn_type)
            writer.writerow([type_name, count, f"{ratio:.2f}"])
    print(f"\n결과가 저장되었습니다: {csv_path}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 행 거리 분포
    ax1 = axes[0, 0]
    row_dists = results['max_row_distances']
    max_row = max(row_dists) if row_dists else 0
    bins = min(50, max_row + 1) if max_row > 0 else 1
    ax1.hist(row_dists, bins=bins, edgecolor='black', alpha=0.7, color='#1f77b4')
    ax1.set_xlabel('최대 행 거리', fontsize=11)
    ax1.set_ylabel('빈도', fontsize=11)
    ax1.set_title('셀 간 최대 행 거리 분포', fontsize=12, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. 열 거리 분포
    ax2 = axes[0, 1]
    col_dists = results['max_col_distances']
    max_col = max(col_dists) if col_dists else 0
    bins = min(50, max_col + 1) if max_col > 0 else 1
    ax2.hist(col_dists, bins=bins, edgecolor='black', alpha=0.7, color='#ff7f0e')
    ax2.set_xlabel('최대 열 거리', fontsize=11)
    ax2.set_ylabel('빈도', fontsize=11)
    ax2.set_title('셀 간 최대 열 거리 분포', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. Manhattan 거리 분포
    ax3 = axes[1, 0]
    manhattan_dists = results['max_manhattan_distances']
    max_man = max(manhattan_dists) if manhattan_dists else 0
    bins = min(50, max_man + 1) if max_man > 0 else 1
    ax3.hist(manhattan_dists, bins=bins, edgecolor='black', alpha=0.7, color='#2ca02c')
    ax3.set_xlabel('최대 Manhattan 거리', fontsize=11)
    ax3.set_ylabel('빈도', fontsize=11)
    ax3.set_title('셀 간 최대 Manhattan 거리 분포', fontsize=12, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. 연결성 분포 파이 차트
    ax4 = axes[1, 1]
    conn_labels = []
    conn_sizes = []
    
    for conn_type, count in connectivity_types.items():
        if count > 0:
            type_name = {'cluster': '인접 (Cluster)', 
                        'scattered': '분산 (Scattered)', 
                        'single': '단일 셀'}.get(conn_type, conn_type)
            conn_labels.append(type_name)
            conn_sizes.append(count)
    
    colors_pie = ['#d62728', '#9467bd', '#8c564b']
    if conn_sizes:
        ax4.pie(conn_sizes, labels=conn_labels, autopct='%1.1f%%', 
               startangle=90, colors=colors_pie[:len(conn_sizes)])
        ax4.set_title('문맥적 인접성 분포', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plot_path = "EDA/results/08_cell_distance_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"시각화가 저장되었습니다: {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()

