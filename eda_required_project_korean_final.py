"""
프로젝트 실행용 필수 EDA 스크립트

실행 예시:
    python eda_required_project.py --data-dir ./data --out-dir ./results/eda

Windows에서 한글이 깨질 경우:
    python eda_required_project.py --data-dir ./data --out-dir ./results/eda --font-path "C:/Windows/Fonts/malgun.ttf"

입력 파일:
    train.csv
    test.csv
    sample_submission.csv

출력:
    results/eda/tables/*.csv
    results/eda/figures/*.png
    results/eda/eda_summary.txt
    results/eda/graph_text_check.txt
"""

import argparse
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams


COLUMN_KR = {
    "id": "식별자",
    "ticker": "종목 코드",
    "start_year": "시작 연도",
    "period_start": "기간 시작일",
    "period_end": "기간 종료일",
    "return_pct": "1년 후 수익률",
    "pe_ttm": "최근 12개월 PER",
    "price_to_book": "주가순자산비율",
    "price_to_sales": "주가매출비율",
    "growth_pe_ratio": "성장 조정 PER",
    "gross_margin": "매출총이익률",
    "operating_margin": "영업이익률",
    "net_margin": "순이익률",
    "roa": "총자산이익률",
    "roe": "자기자본이익률",
    "rote": "유형자기자본이익률",
    "revenue_growth_3y": "3년 매출 성장률",
    "revenue_growth_yoy": "전년 대비 매출 성장률",
    "revenue_ttm": "최근 12개월 매출",
    "net_income_ttm": "최근 12개월 순이익",
    "income_before_tax": "세전이익",
    "eps_basic": "기본 주당순이익",
    "eps_diluted": "희석 주당순이익",
    "total_assets": "총자산",
    "stockholders_equity": "주주자본",
    "current_assets": "유동자산",
    "current_liabilities": "유동부채",
    "long_term_debt": "장기부채",
    "goodwill": "영업권",
    "inventory": "재고자산",
    "current_ratio": "유동비율",
    "quick_ratio": "당좌비율",
    "debt_to_equity": "부채자본비율",
    "dividend_yield": "배당수익률",
    "dividends_ttm": "최근 12개월 배당금",
    "dividends_paid_ttm": "최근 12개월 지급 배당금",
    "shares_outstanding": "발행주식 수",
    "shares_diluted": "희석 주식 수",
    "sector_code": "산업군 코드",
    "missing_ratio": "결측 비율",
    "outlier_ratio": "이상치 비율",
    "mean_std_diff": "표준화 평균 차이",
}


def label_name(col: str) -> str:
    """그래프에 표시할 변수명을 영문변수명(한글설명) 형식으로 반환한다."""
    return f"{col}({COLUMN_KR.get(col, '한글 설명 없음')})"


def label_list(cols):
    return [label_name(str(col)) for col in cols]


def setup_korean_font(font_path=None):
    """matplotlib 한글 표시를 위한 폰트 설정."""
    if font_path:
        font_path = Path(font_path)
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
            rcParams["font.family"] = font_name
        else:
            print(f"지정한 폰트 파일이 없습니다: {font_path}")

    if not font_path:
        system_name = platform.system()
        if system_name == "Windows":
            candidate_fonts = ["Malgun Gothic", "맑은 고딕"]
        elif system_name == "Darwin":
            candidate_fonts = ["AppleGothic"]
        else:
            candidate_fonts = [
                "NanumGothic",
                "Noto Sans CJK KR",
                "Noto Sans KR",
                "Noto Sans CJK JP",
                "DejaVu Sans",
            ]
        rcParams["font.family"] = candidate_fonts

    rcParams["axes.unicode_minus"] = False


def make_dirs(out_dir: Path):
    table_dir = out_dir / "tables"
    figure_dir = out_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    return table_dir, figure_dir


def save_text(path: Path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(str(line) + "\n")


def load_data(data_dir: Path):
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample_submission = pd.read_csv(data_dir / "sample_submission.csv")
    return train, test, sample_submission


def save_basic_structure(train, test, sample_submission, table_dir: Path):
    structure = pd.DataFrame({
        "dataset": ["train", "test", "sample_submission"],
        "rows": [train.shape[0], test.shape[0], sample_submission.shape[0]],
        "columns": [train.shape[1], test.shape[1], sample_submission.shape[1]],
    })

    train_only_cols = sorted(list(set(train.columns) - set(test.columns)))
    test_only_cols = sorted(list(set(test.columns) - set(train.columns)))

    column_diff = pd.DataFrame({
        "type": ["train_only"] * len(train_only_cols) + ["test_only"] * len(test_only_cols),
        "column": train_only_cols + test_only_cols,
        "column_korean": [COLUMN_KR.get(col, "한글 설명 없음") for col in train_only_cols + test_only_cols],
    })

    structure.to_csv(table_dir / "data_structure.csv", index=False, encoding="utf-8-sig")
    column_diff.to_csv(table_dir / "train_test_column_difference.csv", index=False, encoding="utf-8-sig")
    return structure, column_diff


def analyze_submission(sample_submission, table_dir: Path):
    submission_info = pd.DataFrame({
        "column": sample_submission.columns,
        "column_korean": [COLUMN_KR.get(col, "한글 설명 없음") for col in sample_submission.columns],
        "dtype": [sample_submission[col].dtype for col in sample_submission.columns],
        "missing_count": [sample_submission[col].isna().sum() for col in sample_submission.columns],
    })
    submission_info.to_csv(table_dir / "submission_format.csv", index=False, encoding="utf-8-sig")
    return submission_info


def analyze_target(train, target_col: str, table_dir: Path, figure_dir: Path, graph_logs):
    percentiles = [
        0.001, 0.01, 0.05, 0.10,
        0.25, 0.50, 0.75,
        0.90, 0.95, 0.99, 0.999,
    ]

    target_summary = train[target_col].describe(percentiles=percentiles)
    target_summary.to_csv(table_dir / "target_summary.csv", header=["value"], encoding="utf-8-sig")

    target_sign = pd.DataFrame({
        "group": ["음수 수익률", "0 수익률", "양수 수익률"],
        "count": [
            int((train[target_col] < 0).sum()),
            int((train[target_col] == 0).sum()),
            int((train[target_col] > 0).sum()),
        ],
        "ratio": [
            float((train[target_col] < 0).mean()),
            float((train[target_col] == 0).mean()),
            float((train[target_col] > 0).mean()),
        ],
    })
    target_sign.to_csv(table_dir / "target_sign_ratio.csv", index=False, encoding="utf-8-sig")

    x_label = label_name(target_col)

    title = f"{x_label} 분포"
    plt.figure(figsize=(8, 5))
    plt.hist(train[target_col].dropna(), bins=100)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel("데이터 개수")
    plt.tight_layout()
    plt.savefig(figure_dir / "target_distribution_hist.png", dpi=150)
    plt.close()
    graph_logs.append(f"target_distribution_hist.png | 제목: {title} | x축: {x_label} | y축: 데이터 개수")

    title = f"{x_label} 박스플롯"
    plt.figure(figsize=(8, 4))
    plt.boxplot(train[target_col].dropna(), vert=False)
    plt.title(title)
    plt.xlabel(x_label)
    plt.tight_layout()
    plt.savefig(figure_dir / "target_boxplot.png", dpi=150)
    plt.close()
    graph_logs.append(f"target_boxplot.png | 제목: {title} | x축: {x_label}")

    clipped = train[target_col].clip(
        lower=train[target_col].quantile(0.01),
        upper=train[target_col].quantile(0.99),
    )

    title = f"{x_label} 분위수 절단 후 분포"
    plt.figure(figsize=(8, 5))
    plt.hist(clipped.dropna(), bins=100)
    plt.title(title)
    plt.xlabel(f"{x_label} 1%~99% 범위")
    plt.ylabel("데이터 개수")
    plt.tight_layout()
    plt.savefig(figure_dir / "target_distribution_clipped_hist.png", dpi=150)
    plt.close()
    graph_logs.append(f"target_distribution_clipped_hist.png | 제목: {title} | x축: {x_label} 1%~99% 범위 | y축: 데이터 개수")

    return target_summary, target_sign


def analyze_year(train, target_col: str, table_dir: Path, figure_dir: Path, graph_logs):
    if "start_year" not in train.columns:
        return None

    year_summary = train.groupby("start_year")[target_col].agg(["count", "mean", "median", "std", "min", "max"])
    year_summary.to_csv(table_dir / "yearly_target_summary.csv", encoding="utf-8-sig")

    years = sorted(train["start_year"].dropna().unique())
    data_by_year = [train.loc[train["start_year"] == year, target_col].dropna() for year in years]

    title = "시작 연도별 1년 후 수익률 분포"
    plt.figure(figsize=(8, 5))
    plt.boxplot(data_by_year, labels=[str(int(y)) for y in years], showfliers=False)
    plt.title(title)
    plt.xlabel(label_name("start_year"))
    plt.ylabel(label_name(target_col))
    plt.tight_layout()
    plt.savefig(figure_dir / "yearly_target_boxplot_no_fliers.png", dpi=150)
    plt.close()
    graph_logs.append(f"yearly_target_boxplot_no_fliers.png | 제목: {title} | x축: {label_name('start_year')} | y축: {label_name(target_col)}")

    title = "시작 연도별 평균 1년 후 수익률"
    plt.figure(figsize=(8, 5))
    plt.bar(year_summary.index.astype(str), year_summary["mean"])
    plt.title(title)
    plt.xlabel(label_name("start_year"))
    plt.ylabel(f"평균 {label_name(target_col)}")
    plt.tight_layout()
    plt.savefig(figure_dir / "yearly_target_mean.png", dpi=150)
    plt.close()
    graph_logs.append(f"yearly_target_mean.png | 제목: {title} | x축: {label_name('start_year')} | y축: 평균 {label_name(target_col)}")

    return year_summary


def analyze_missing(train, test, table_dir: Path, figure_dir: Path, graph_logs):
    missing_table = pd.DataFrame({
        "missing_count": train.isnull().sum(),
        "missing_ratio": train.isnull().mean(),
    }).sort_values("missing_ratio", ascending=False)
    missing_table.to_csv(table_dir / "train_missing_summary.csv", encoding="utf-8-sig")

    common_cols = [col for col in train.columns if col in test.columns]
    missing_compare = pd.DataFrame({
        "train_missing_ratio": train[common_cols].isnull().mean(),
        "test_missing_ratio": test[common_cols].isnull().mean(),
    })
    missing_compare["diff"] = (missing_compare["train_missing_ratio"] - missing_compare["test_missing_ratio"]).abs()
    missing_compare = missing_compare.sort_values("diff", ascending=False)
    missing_compare.to_csv(table_dir / "train_test_missing_compare.csv", encoding="utf-8-sig")

    top_missing = missing_table[missing_table["missing_count"] > 0].head(30)
    title = "결측 비율 상위 30개 변수"
    plt.figure(figsize=(14, 7))
    plt.bar(label_list(top_missing.index), top_missing["missing_ratio"])
    plt.xticks(rotation=90)
    plt.title(title)
    plt.xlabel("변수명(한글 설명)")
    plt.ylabel("결측 비율")
    plt.tight_layout()
    plt.savefig(figure_dir / "top_missing_ratios.png", dpi=150)
    plt.close()
    graph_logs.append(f"top_missing_ratios.png | 제목: {title} | x축: 변수명(한글 설명) | y축: 결측 비율")

    top_diff = missing_compare.head(20)
    title = "학습/테스트 결측 비율 차이 상위 20개 변수"
    x = np.arange(len(top_diff))
    width = 0.35
    plt.figure(figsize=(14, 7))
    plt.bar(x - width / 2, top_diff["train_missing_ratio"], width, label="학습 데이터")
    plt.bar(x + width / 2, top_diff["test_missing_ratio"], width, label="테스트 데이터")
    plt.xticks(x, label_list(top_diff.index), rotation=90)
    plt.title(title)
    plt.xlabel("변수명(한글 설명)")
    plt.ylabel("결측 비율")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "train_test_missing_difference.png", dpi=150)
    plt.close()
    graph_logs.append(f"train_test_missing_difference.png | 제목: {title} | x축: 변수명(한글 설명) | y축: 결측 비율 | 범례: 학습 데이터, 테스트 데이터")

    return missing_table, missing_compare


def get_iqr_outlier_info(df, col):
    s = df[col].dropna()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
    return {
        "feature": col,
        "feature_korean": COLUMN_KR.get(col, "한글 설명 없음"),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "outlier_count": int(outlier_mask.sum()),
        "outlier_ratio": float(outlier_mask.mean()),
    }


def analyze_outliers(train, target_col: str, table_dir: Path, figure_dir: Path, graph_logs):
    num_cols = train.select_dtypes(include="number").columns.tolist()
    outlier_table = pd.DataFrame([
        get_iqr_outlier_info(train, col)
        for col in num_cols
        if train[col].notnull().sum() > 0
    ]).sort_values("outlier_ratio", ascending=False)
    outlier_table.to_csv(table_dir / "outlier_summary.csv", index=False, encoding="utf-8-sig")

    top_outlier = outlier_table.head(20)
    title = "IQR 기준 이상치 비율 상위 20개 변수"
    plt.figure(figsize=(10, 7))
    plt.barh(label_list(top_outlier["feature"])[::-1], top_outlier["outlier_ratio"].to_numpy()[::-1])
    plt.title(title)
    plt.xlabel("이상치 비율")
    plt.ylabel("변수명(한글 설명)")
    plt.tight_layout()
    plt.savefig(figure_dir / "top_outlier_ratios.png", dpi=150)
    plt.close()
    graph_logs.append(f"top_outlier_ratios.png | 제목: {title} | x축: 이상치 비율 | y축: 변수명(한글 설명)")

    target_outlier = pd.DataFrame([get_iqr_outlier_info(train, target_col)])
    target_outlier.to_csv(table_dir / "target_outlier_info.csv", index=False, encoding="utf-8-sig")
    return outlier_table, target_outlier


def analyze_correlation(train, target_col: str, table_dir: Path, figure_dir: Path, graph_logs):
    train_num = train.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)

    pearson_corr = train_num.corr(method="pearson")[target_col].drop(target_col)
    pearson_corr = pearson_corr.sort_values(key=abs, ascending=False)

    spearman_corr = train_num.corr(method="spearman")[target_col].drop(target_col)
    spearman_corr = spearman_corr.sort_values(key=abs, ascending=False)

    corr_compare = pd.DataFrame({
        "pearson": pearson_corr,
        "spearman": spearman_corr,
        "pearson_abs": pearson_corr.abs(),
        "spearman_abs": spearman_corr.abs(),
    })
    corr_compare.to_csv(table_dir / "target_correlation_summary.csv", encoding="utf-8-sig")

    top = pearson_corr.head(20).sort_values()
    title = "1년 후 수익률과의 피어슨 상관계수 상위 20개 변수"
    plt.figure(figsize=(9, 7))
    plt.barh(label_list(top.index), top.values)
    plt.title(title)
    plt.xlabel("피어슨 상관계수")
    plt.ylabel("변수명(한글 설명)")
    plt.tight_layout()
    plt.savefig(figure_dir / "pearson_corr_top20.png", dpi=150)
    plt.close()
    graph_logs.append(f"pearson_corr_top20.png | 제목: {title} | x축: 피어슨 상관계수 | y축: 변수명(한글 설명)")

    top = spearman_corr.head(20).sort_values()
    title = "1년 후 수익률과의 스피어만 상관계수 상위 20개 변수"
    plt.figure(figsize=(9, 7))
    plt.barh(label_list(top.index), top.values)
    plt.title(title)
    plt.xlabel("스피어만 상관계수")
    plt.ylabel("변수명(한글 설명)")
    plt.tight_layout()
    plt.savefig(figure_dir / "spearman_corr_top20.png", dpi=150)
    plt.close()
    graph_logs.append(f"spearman_corr_top20.png | 제목: {title} | x축: 스피어만 상관계수 | y축: 변수명(한글 설명)")

    return pearson_corr, spearman_corr, corr_compare


def analyze_train_test_distribution(train, test, table_dir: Path, figure_dir: Path, graph_logs):
    common_cols = [col for col in train.columns if col in test.columns]
    common_num_cols = [
        col for col in common_cols
        if pd.api.types.is_numeric_dtype(train[col]) and pd.api.types.is_numeric_dtype(test[col])
    ]

    compare_table = pd.DataFrame({
        "train_mean": train[common_num_cols].mean(),
        "test_mean": test[common_num_cols].mean(),
        "train_median": train[common_num_cols].median(),
        "test_median": test[common_num_cols].median(),
        "train_std": train[common_num_cols].std(),
        "test_std": test[common_num_cols].std(),
        "train_missing": train[common_num_cols].isnull().mean(),
        "test_missing": test[common_num_cols].isnull().mean(),
    })
    compare_table["mean_abs_diff"] = (compare_table["train_mean"] - compare_table["test_mean"]).abs()
    compare_table["mean_std_diff"] = compare_table["mean_abs_diff"] / compare_table["train_std"].replace(0, np.nan)
    compare_table["missing_abs_diff"] = (compare_table["train_missing"] - compare_table["test_missing"]).abs()
    compare_table.to_csv(table_dir / "train_test_numeric_distribution_compare.csv", encoding="utf-8-sig")

    top_mean_diff = compare_table.sort_values("mean_std_diff", ascending=False).head(20)
    title = "학습/테스트 평균 차이 상위 20개 변수"
    plt.figure(figsize=(10, 7))
    plt.barh(label_list(top_mean_diff.index)[::-1], top_mean_diff["mean_std_diff"].to_numpy()[::-1])
    plt.title(title)
    plt.xlabel("학습 표준편차 대비 평균 차이")
    plt.ylabel("변수명(한글 설명)")
    plt.tight_layout()
    plt.savefig(figure_dir / "train_test_mean_std_diff_top20.png", dpi=150)
    plt.close()
    graph_logs.append(f"train_test_mean_std_diff_top20.png | 제목: {title} | x축: 학습 표준편차 대비 평균 차이 | y축: 변수명(한글 설명)")

    check_cols = ["pe_ttm", "price_to_sales", "revenue_growth_yoy", "revenue_ttm", "total_assets"]
    for col in check_cols:
        if col not in train.columns or col not in test.columns:
            continue

        lower = train[col].quantile(0.01)
        upper = train[col].quantile(0.99)
        train_values = train.loc[(train[col] >= lower) & (train[col] <= upper), col].dropna()
        test_values = test.loc[(test[col] >= lower) & (test[col] <= upper), col].dropna()

        x_label = label_name(col)
        title = f"학습/테스트 분포 비교: {x_label}"
        plt.figure(figsize=(8, 5))
        plt.hist(train_values, bins=60, alpha=0.5, label="학습 데이터", density=True)
        plt.hist(test_values, bins=60, alpha=0.5, label="테스트 데이터", density=True)
        plt.title(title)
        plt.xlabel(x_label)
        plt.ylabel("밀도")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figure_dir / f"train_test_distribution_{col}.png", dpi=150)
        plt.close()
        graph_logs.append(f"train_test_distribution_{col}.png | 제목: {title} | x축: {x_label} | y축: 밀도 | 범례: 학습 데이터, 테스트 데이터")

    return compare_table


def analyze_ticker_and_leakage(train, test, table_dir: Path):
    ticker_overlap = len(set(train["ticker"]) & set(test["ticker"]))
    ticker_info = pd.DataFrame({
        "item": ["train_unique_ticker", "test_unique_ticker", "ticker_overlap"],
        "item_korean": ["학습 데이터 고유 종목 수", "테스트 데이터 고유 종목 수", "학습/테스트 공통 종목 수"],
        "value": [train["ticker"].nunique(), test["ticker"].nunique(), ticker_overlap],
    })
    ticker_info.to_csv(table_dir / "ticker_overlap_summary.csv", index=False, encoding="utf-8-sig")

    if "start_year" in train.columns and "start_year" in test.columns:
        train_year = train["start_year"].value_counts().sort_index().rename("train_count")
        test_year = test["start_year"].value_counts().sort_index().rename("test_count")
        year_dist = pd.concat([train_year, test_year], axis=1).fillna(0).astype(int)
        year_dist.to_csv(table_dir / "train_test_year_distribution.csv", encoding="utf-8-sig")
    else:
        year_dist = None

    remove_cols = pd.DataFrame({
        "column": ["id", "ticker", "period_start", "period_end", "return_pct"],
        "column_korean": [COLUMN_KR.get(col, "한글 설명 없음") for col in ["id", "ticker", "period_start", "period_end", "return_pct"]],
        "reason": [
            "식별자",
            "학습/테스트 종목이 겹치지 않음",
            "학습 데이터에만 존재",
            "학습 데이터에만 존재",
            "예측 대상",
        ],
    })
    remove_cols.to_csv(table_dir / "feature_remove_candidates.csv", index=False, encoding="utf-8-sig")
    return ticker_info, year_dist, remove_cols


def write_summary(out_dir: Path, structure, column_diff, target_summary, target_sign, year_summary,
                  missing_table, missing_compare, outlier_table, target_outlier,
                  pearson_corr, spearman_corr, ticker_info):
    lines = []
    lines.append("필수 EDA 요약")
    lines.append("=" * 60)
    lines.append("")
    lines.append("[데이터 구조]")
    lines.append(structure.to_string(index=False))
    lines.append("")
    lines.append("[학습/테스트 컬럼 차이]")
    lines.append(column_diff.to_string(index=False))
    lines.append("")
    lines.append("[return_pct(1년 후 수익률) 요약]")
    lines.append(target_summary.to_string())
    lines.append("")
    lines.append("[return_pct(1년 후 수익률) 부호 비율]")
    lines.append(target_sign.to_string(index=False))
    lines.append("")
    if year_summary is not None:
        lines.append("[시작 연도별 return_pct(1년 후 수익률) 요약]")
        lines.append(year_summary.to_string())
        lines.append("")
    lines.append("[결측률 상위 20개]")
    lines.append(missing_table.head(20).to_string())
    lines.append("")
    lines.append("[학습/테스트 결측률 차이 상위 20개]")
    lines.append(missing_compare.head(20).to_string())
    lines.append("")
    lines.append("[이상치 비율 상위 20개]")
    lines.append(outlier_table.head(20).to_string(index=False))
    lines.append("")
    lines.append("[return_pct(1년 후 수익률) 이상치 정보]")
    lines.append(target_outlier.to_string(index=False))
    lines.append("")
    lines.append("[피어슨 상관계수 상위 20개]")
    lines.append(pearson_corr.head(20).to_string())
    lines.append("")
    lines.append("[스피어만 상관계수 상위 20개]")
    lines.append(spearman_corr.head(20).to_string())
    lines.append("")
    lines.append("[종목 코드 구조]")
    lines.append(ticker_info.to_string(index=False))
    save_text(out_dir / "eda_summary.txt", lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=".")
    parser.add_argument("--out-dir", type=str, default="results/eda")
    parser.add_argument("--target-col", type=str, default="return_pct")
    parser.add_argument("--font-path", type=str, default=None)
    args = parser.parse_args()

    setup_korean_font(args.font_path)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    target_col = args.target_col
    table_dir, figure_dir = make_dirs(out_dir)
    graph_logs = []

    train, test, sample_submission = load_data(data_dir)

    structure, column_diff = save_basic_structure(train, test, sample_submission, table_dir)
    analyze_submission(sample_submission, table_dir)
    target_summary, target_sign = analyze_target(train, target_col, table_dir, figure_dir, graph_logs)
    year_summary = analyze_year(train, target_col, table_dir, figure_dir, graph_logs)
    missing_table, missing_compare = analyze_missing(train, test, table_dir, figure_dir, graph_logs)
    outlier_table, target_outlier = analyze_outliers(train, target_col, table_dir, figure_dir, graph_logs)
    pearson_corr, spearman_corr, corr_compare = analyze_correlation(train, target_col, table_dir, figure_dir, graph_logs)
    analyze_train_test_distribution(train, test, table_dir, figure_dir, graph_logs)
    ticker_info, year_dist, remove_cols = analyze_ticker_and_leakage(train, test, table_dir)

    write_summary(
        out_dir, structure, column_diff, target_summary, target_sign, year_summary,
        missing_table, missing_compare, outlier_table, target_outlier,
        pearson_corr, spearman_corr, ticker_info,
    )

    save_text(out_dir / "graph_text_check.txt", graph_logs)

    print("EDA 실행 완료")
    print(f"표 저장 위치: {table_dir}")
    print(f"그래프 저장 위치: {figure_dir}")
    print(f"요약 저장 위치: {out_dir / 'eda_summary.txt'}")
    print(f"그래프 문구 확인 파일: {out_dir / 'graph_text_check.txt'}")


if __name__ == "__main__":
    main()
