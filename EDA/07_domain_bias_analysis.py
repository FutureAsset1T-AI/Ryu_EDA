#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
표의 주제별(Domain) 편향성 분석

ToTTo는 위키피디아를 기반으로 하므로 스포츠, 정치, 지리 등 특정 주제에 
데이터가 쏠려 있을 수 있습니다.

분석 내용:
    키워드 기반 도메인 분류: table_page_title이나 table_section_title에서 
    자주 등장하는 핵심 단어를 추출하여 도메인별 분포를 확인합니다.

사용 데이터:
    - totto_data/totto_train_data.jsonl

출력 형식:
    - 도메인별 분포 통계
    - 주요 키워드 분석
    - 시각화
"""

import os
import json
import csv
import re
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
from collections import Counter


def classify_domain(page_title, section_title):
    """
    제목을 기반으로 도메인을 분류합니다.
    
    Args:
        page_title: 페이지 제목
        section_title: 섹션 제목
        
    Returns:
        str: 도메인 이름
    """
    text = f"{page_title} {section_title}".lower()
    
    # 도메인 키워드 정의
    domain_keywords = {
        'Sports': ['season', 'game', 'match', 'championship', 'tournament', 
                  'league', 'player', 'team', 'score', 'win', 'loss', 
                  'olympics', 'world cup', 'soccer', 'football', 'basketball',
                  'baseball', 'tennis', 'golf', 'hockey'],
        'Politics': ['election', 'president', 'governor', 'mayor', 'senator',
                    'congress', 'parliament', 'vote', 'party', 'candidate',
                    'government', 'minister', 'prime minister'],
        'Geography': ['population', 'city', 'country', 'state', 'province',
                     'region', 'area', 'capital', 'border', 'mountain',
                     'river', 'lake', 'island', 'continent'],
        'History': ['war', 'battle', 'empire', 'kingdom', 'dynasty', 'century',
                   'ancient', 'medieval', 'historical', 'timeline'],
        'Science': ['discovery', 'invention', 'experiment', 'research', 'theory',
                   'scientist', 'nobel', 'chemistry', 'physics', 'biology'],
        'Entertainment': ['film', 'movie', 'actor', 'actress', 'director',
                        'award', 'oscar', 'grammy', 'album', 'song', 'music'],
        'Business': ['company', 'corporation', 'revenue', 'profit', 'market',
                    'stock', 'ceo', 'business', 'industry', 'trade'],
        'Education': ['university', 'college', 'school', 'student', 'degree',
                     'academic', 'professor', 'education'],
        'List': ['list of', 'list', 'index', 'catalog', 'directory']
    }
    
    # 각 도메인별 매칭 점수 계산
    domain_scores = {}
    for domain, keywords in domain_keywords.items():
        score = sum(1 for keyword in keywords if keyword in text)
        if score > 0:
            domain_scores[domain] = score
    
    if domain_scores:
        # 가장 높은 점수의 도메인 반환
        return max(domain_scores, key=domain_scores.get)
    
    return 'Other'


def analyze_domain_bias(data_file):
    """
    도메인 편향성을 분석합니다.
    
    Args:
        data_file: JSONL 파일 경로
        
    Returns:
        dict: 분석 결과
    """
    domain_counts = Counter()
    all_keywords = []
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
                
                # 도메인 분류
                domain = classify_domain(page_title, section_title)
                domain_counts[domain] += 1
                
                # 키워드 추출 (단어 단위)
                combined_text = f"{page_title} {section_title}".lower()
                words = re.findall(r'\b[a-z]{3,}\b', combined_text)
                all_keywords.extend(words)
                
            except json.JSONDecodeError as e:
                print(f"경고: {line_num}번째 줄 JSON 파싱 오류: {e}")
                continue
            except Exception as e:
                print(f"경고: {line_num}번째 줄 처리 오류: {e}")
                continue
    
    if total_examples == 0:
        return None
    
    # 상위 키워드 추출
    keyword_counts = Counter(all_keywords)
    top_keywords = keyword_counts.most_common(20)
    
    return {
        'domain_counts': dict(domain_counts),
        'top_keywords': top_keywords,
        'total_examples': total_examples
    }


def main():
    """메인 함수"""
    data_file = "totto_data/totto_train_data.jsonl"
    
    print("=" * 60)
    print("표의 주제별(Domain) 편향성 분석")
    print("=" * 60)
    print()
    
    results = analyze_domain_bias(data_file)
    
    if results is None:
        print("분석할 데이터가 없습니다.")
        return
    
    total_examples = results['total_examples']
    domain_counts = results['domain_counts']
    
    # 1. 도메인별 분포
    print("1. 도메인별 분포")
    print("-" * 60)
    for domain, count in sorted(domain_counts.items(), key=lambda x: x[1], reverse=True):
        ratio = (count / total_examples * 100) if total_examples > 0 else 0
        print(f"  {domain:20} {count:>8} ({ratio:>5.2f}%)")
    print()
    
    # 2. 주요 키워드
    print("2. 주요 키워드 (상위 20개)")
    print("-" * 60)
    for keyword, count in results['top_keywords']:
        print(f"  {keyword:20} {count:>8}")
    print()
    
    print("=" * 60)
    print("분석 완료")
    print("=" * 60)
    
    # 결과 저장
    os.makedirs("EDA/results", exist_ok=True)
    
    # CSV 저장
    csv_path = "EDA/results/07_domain_bias_analysis.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["항목", "값"])
        writer.writerow(["전체 예제", total_examples])
        writer.writerow([])
        writer.writerow(["도메인", "개수", "비율(%)"])
        for domain, count in sorted(domain_counts.items(), key=lambda x: x[1], reverse=True):
            ratio = (count / total_examples * 100) if total_examples > 0 else 0
            writer.writerow([domain, count, f"{ratio:.2f}"])
        writer.writerow([])
        writer.writerow(["키워드", "빈도"])
        for keyword, count in results['top_keywords']:
            writer.writerow([keyword, count])
    print(f"\n결과가 저장되었습니다: {csv_path}")
    
    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 1. 도메인별 분포 막대 그래프
    ax1 = axes[0]
    domains = list(domain_counts.keys())
    counts = list(domain_counts.values())
    # 정렬
    sorted_data = sorted(zip(domains, counts), key=lambda x: x[1], reverse=True)
    domains, counts = zip(*sorted_data)
    
    colors = plt.cm.Set3(range(len(domains)))
    bars = ax1.barh(domains, counts, color=colors)
    ax1.set_xlabel('예제 개수', fontsize=11)
    ax1.set_ylabel('도메인', fontsize=11)
    ax1.set_title('도메인별 분포', fontsize=12, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # 값 표시
    for i, (bar, count) in enumerate(zip(bars, counts)):
        ax1.text(count, bar.get_y() + bar.get_height()/2,
                f' {count}',
                ha='left', va='center')
    
    # 2. 상위 키워드 막대 그래프
    ax2 = axes[1]
    top_10_keywords = results['top_keywords'][:10]
    keywords = [k[0] for k in top_10_keywords]
    keyword_counts = [k[1] for k in top_10_keywords]
    
    bars2 = ax2.barh(keywords, keyword_counts, color='#2ca02c')
    ax2.set_xlabel('빈도', fontsize=11)
    ax2.set_ylabel('키워드', fontsize=11)
    ax2.set_title('상위 10개 키워드', fontsize=12, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    # 값 표시
    for bar, count in zip(bars2, keyword_counts):
        ax2.text(count, bar.get_y() + bar.get_height()/2,
                f' {count}',
                ha='left', va='center')
    
    plt.tight_layout()
    plot_path = "EDA/results/07_domain_bias_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"시각화가 저장되었습니다: {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()

